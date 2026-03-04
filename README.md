# SciClaimEval Pipeline

A modular system for cross-modal scientific claim verification, targeting the [NTCIR-19 SciClaimEval shared task](https://sciclaimeval.github.io/).

## Architecture

```
run.py                        CLI entry point
sciclaimeval/
├── config.py                 YAML config loading & validation (Pydantic)
├── pipeline.py               Main orchestrator
├── data/
│   ├── types.py              Core data models (Claim, ClaimPair, etc.)
│   ├── loader.py             JSON data loading with path resolution
│   └── pair_builder.py       Reconstruct claim pairs from flat lists
├── evidence/
│   ├── table_parser.py       LaTeX/HTML/JSON → Markdown table conversion
│   ├── figure_diff.py        Pixel-diff detection between paired figures
│   └── context.py            Context routing + paper-level RAG retrieval
├── models/
│   ├── base.py               Abstract VLM backend interface
│   ├── parsing.py            Shared response parsing (label extraction)
│   ├── openai_vlm.py         OpenAI-compatible backend (also used by OpenRouter)
│   ├── anthropic_vlm.py      Anthropic API backend (direct)
│   ├── google_vlm.py         Google Gemini API backend (direct)
│   ├── local_vlm.py          Local vLLM backend (Qwen3-VL, InternVL)
│   └── registry.py           Backend factory (routes OpenRouter via OpenAI client)
├── prompts/
│   ├── templates.py          Prompt templates for both subtasks
│   └── strategies.py         Strategy orchestration (independent / joint_pair / decomposition)
└── ensemble/
    └── aggregator.py         Weighted voting + pair-consistency enforcement
```

## Key Methods

| Method | Module | Description |
|---|---|---|
| **Joint Pair Reasoning** | `prompts/strategies.py` | Presents both evidence images simultaneously; directly optimises pair accuracy |
| **Multi-Format Tables** | `evidence/table_parser.py` | Parses LaTeX/HTML into structured Markdown, bypassing vision errors |
| **Figure Diff Detection** | `evidence/figure_diff.py` | Highlights pixel-level differences between paired evidence images |
| **Context-Conditioned Routing** | `evidence/context.py` | Routes by `use_context` field; retrieves from full paper when needed |
| **Multi-Model Ensemble** | `models/`, `ensemble/` | Queries multiple VLMs (API + local) with self-consistency sampling |
| **Pair-Consistency Enforcement** | `ensemble/aggregator.py` | Forces one Supported + one Refuted per pair; flips the less confident prediction |
| **Decomposition Pipeline** | `prompts/strategies.py` | Two-stage: parse evidence exhaustively, then verify claim against parsed content |

## Setup

```bash
pip install -r requirements.txt
```

For local models (Linux with GPUs only):
```bash
pip install vllm
```

## Configuration

Copy and edit `config.yaml`. All run-specific parameters live here:

- **API keys** — by default all models route through [OpenRouter](https://openrouter.ai/).
  Set your key via environment variable or in the config:
  - `SCICLAIMEVAL_OPENROUTER_API_KEY`
  - Direct provider keys are also supported: `SCICLAIMEVAL_OPENAI_API_KEY`, `SCICLAIMEVAL_ANTHROPIC_API_KEY`, `SCICLAIMEVAL_GOOGLE_API_KEY`
- **Data paths** — point `data.data_dir` to your local dataset clone
- **Models** — enable/disable backends in the `models` list.
  OpenRouter model IDs follow the `<vendor>/<model>` convention (e.g. `openai/o4-mini`).
  Browse available models at https://openrouter.ai/models
- **Inference** — `num_samples` (self-consistency N), `temperature`, `max_concurrency`
- **Strategy** — `joint_pair`, `independent`, or `decomposition`
- **Ensemble** — voting method + pair consistency toggle

## Data Preparation

1. Clone the dataset from HuggingFace:
   ```bash
   git lfs install
   git clone https://huggingface.co/datasets/alabnii/sciclaimeval-shared-task ./sciclaimeval-data
   ```

2. The cloned repo has this layout:
   ```
   sciclaimeval-data/
   └── data/
       ├── dev_task1_release.json    # Dev set — Task 1 (Claim Label Prediction)
       ├── dev_task2_release.json    # Dev set — Task 2 (Claim Evidence Prediction)
       ├── figures/dev/              # Figure evidence PNGs
       ├── tables_png/dev/           # Table evidence PNGs
       ├── tables/dev/               # Table source files (.tex / .html)
       └── papers/dev/               # Full paper JSON files
   ```

3. Set `data.data_dir` in `config.yaml` to the **`data/`** subdirectory:
   ```yaml
   data:
     data_dir: "./sciclaimeval-data/data"
   ```
   Evidence paths in the JSON (e.g. `tables_png/dev/val_tab_0001.png`) are resolved relative to this directory.

4. **Test set**: When released, place `task1_test_input.json` / `task2_test_input.json` in the same `data/` directory and set `split: "test"` in the config. Test inputs lack `label`, `operation`, `detail_others`, and `claim_id_pair` fields.

## Usage

### Full pipeline
```bash
python run.py -c config.yaml
```

### CLI overrides
```bash
# Run only Task 1 with joint pair strategy, 20 self-consistency samples
python run.py -c config.yaml --task 1 --strategy joint_pair -n 20

# Run on test split
python run.py -c config.yaml --split test

# Verbose logging
python run.py -c config.yaml -v
```

### Output

Results are written to `results/` (configurable):
- `task1_predictions.json` — submission-ready format for Subtask 1
- `task2_predictions.json` — submission-ready format for Subtask 2

## Local Model Serving

You can also run models locally via vLLM (e.g. Qwen3-VL-30B-A3B on 2× A100),
or route them through OpenRouter if the model is available there.

### Via OpenRouter (no GPU needed)
```yaml
- name: "qwen3-vl-30b"
  provider: "openrouter"
  model_id: "qwen/qwen3-vl-30b-a3b"
  enabled: true
```

### Via local vLLM server
1. Start the vLLM server:
   ```bash
   python -m vllm.entrypoints.openai.api_server \
       --model Qwen/Qwen3-VL-30B-A3B \
       --tensor-parallel-size 2 \
       --gpu-memory-utilization 0.90 \
       --port 8100
   ```

2. Enable the model in `config.yaml`:
   ```yaml
   - name: "qwen3-vl-30b"
     provider: "local"
     model_id: "Qwen/Qwen3-VL-30B-A3B"
     enabled: true
     local:
       port: 8100
   ```

## Evaluation

Use the official evaluation script:
```bash
python run_eval.py --task task1 \
    --ground_truth_task1 data/task1_dev.json \
    --pred_task1 results/task1_predictions.json
```
