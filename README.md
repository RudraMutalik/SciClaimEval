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
│   ├── table_ocr.py          PNG table OCR with a plain-text disk cache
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
| **Table OCR** | `evidence/table_ocr.py` | Extracts auxiliary text directly from rendered table PNGs and caches it |
| **Figure Diff Detection** | `evidence/figure_diff.py` | Highlights pixel-level differences between paired evidence images |
| **Context-Conditioned Routing** | `evidence/context.py` | Routes by `use_context` field; retrieves from full paper when needed |
| **Multi-Model Ensemble** | `models/`, `ensemble/` | Queries multiple VLMs (API + local) with self-consistency sampling |
| **Pair-Consistency Enforcement** | `ensemble/aggregator.py` | Forces one Supported + one Refuted per pair; flips the less confident prediction |
| **Decomposition Pipeline** | `prompts/strategies.py` | Two-stage: parse evidence exhaustively, then verify claim against parsed content |

## Setup

```bash
pip install -r requirements.txt
```

Table OCR also requires the Tesseract executable to be installed and available
on `PATH`. Confirm the installation with `tesseract --version`.

For local models (Linux with GPUs only):
```bash
pip install vllm
```

## Configuration

On a fresh checkout, copy the example and edit `config.yaml` for your run.

```bash
cp config.example.yaml config.yaml
```

The example runs both dev subtasks with one sample per request. It uses GPT-4o mini through OpenRouter. [Model details](https://openrouter.ai/openai/gpt-4o-mini)

- **API keys** — set `SCICLAIMEVAL_OPENROUTER_API_KEY` in your environment for the example model. Direct providers use `SCICLAIMEVAL_OPENAI_API_KEY`, `SCICLAIMEVAL_ANTHROPIC_API_KEY`, `SCICLAIMEVAL_GOOGLE_API_KEY`, or `SCICLAIMEVAL_GROK_API_KEY`.
- **Data paths** — point `data.data_dir` to your local dataset clone
- **Models** — enable/disable backends in the `models` list.
  OpenRouter model IDs follow the `<vendor>/<model>` convention (e.g. `openai/o4-mini`).
  Browse available models at https://openrouter.ai/models
- **Inference** — `num_samples` (self-consistency N), `temperature`, `max_concurrency`
- **Evidence** — enable table OCR and choose its plain-text cache directory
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
       └── papers/dev/               # Full paper JSON files
   ```

3. Set `data.data_dir` in `config.yaml` to the **`data/`** subdirectory:
   ```yaml
   data:
     data_dir: "./sciclaimeval-data/data"
   ```
   Evidence paths in the JSON (e.g. `tables_png/dev/val_tab_0001.png`) are resolved relative to this directory.
   Table evidence is read only from these PNG files; optional LaTeX/HTML table
   sources supplied with the dataset are not used.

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

## Dry Run

Before spending API credits, use `--dry` to preview the workload:

```bash
python run.py -c config.yaml --dry
```

This builds all prompts and payloads without making any API calls, then prints a per-model breakdown of:
- Number of API calls
- Estimated input tokens (text + image)
- Worst-case output tokens (assumes every response hits `max_tokens`)

Combine with other CLI flags to scope the estimate:
```bash
# Estimate for Task 1 only, 5 samples, limited to 10 claims
python run.py -c config.yaml --dry --task 1 -n 5 -l 10
```

## Result Caching

The pipeline caches VLM responses to disk so repeated runs skip already-completed work. This is useful when iterating on ensemble settings, adding new models, or recovering from partial failures.

### How it works

- Each response is cached per **(model, provider, model_id, prompt content)**.
- The prompt hash covers the full text prompt and all image data, so the cache auto-invalidates when you change strategy, templates, evidence processing, or context settings.
- On a cache hit with enough samples, the backend is skipped entirely. If the cache has fewer responses than `num_samples`, only the deficit is queried and the results are merged.
- **Only currently-enabled models are loaded from cache.** Disabling a model excludes its cached responses from the ensemble, as if they never existed. Re-enabling it picks them back up.

### Cache layout

```
cache/
  ocr/
    tables_png/dev/
      val_tab_0001.txt
  task1/
    o4-mini__openrouter__openai_o4-mini/
      c001_a1b2c3d4e5f6.json
      c002_f6e5d4c3b2a1.json
    qwen3-vl-30b__local__Qwen_Qwen3-VL-30B-A3B/
      ...
  task2/
    ...
```

Each JSON file stores a list of serialised `VLMResponse` objects for one claim+model combination.

### Configuration

```yaml
cache:
  enabled: true     # Set to false to disable caching entirely
  dir: "./cache"    # Cache directory (created automatically)
```

To clear cache for a specific model, delete its directory under `cache/task{N}/`. To clear everything:
```bash
rm -rf ./cache
```

## Evaluation

The pipeline scores predictions against the gold labels at the end of each development run. To generate predictions and see metrics for both subtasks, run this from the project root.

```bash
python run.py -c config.yaml --split dev
```

Task 1 reports claim accuracy, macro precision, recall and F1, and pair accuracy. Task 2 reports evidence-selection accuracy. The organizers also publish their [official evaluation code](https://github.com/SciClaimEval/sciclaimeval-shared-task#evaluation).
