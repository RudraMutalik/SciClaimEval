"""Configuration loading and validation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    dataset_id: str = "alabnii/sciclaimeval-shared-task"
    data_dir: str = "./data"
    split: Literal["dev", "test"] = "dev"
    limit: int | None = None  # Limit to N claims/samples per task (test run)


class TaskConfig(BaseModel):
    subtasks: list[int] = [1, 2]


class APIKeysConfig(BaseModel):
    openai: str = ""
    anthropic: str = ""
    google: str = ""
    openrouter: str = ""
    grok: str = ""

    @model_validator(mode="after")
    def _fill_from_env(self) -> "APIKeysConfig":
        env_map = {
            "openai": "SCICLAIMEVAL_OPENAI_API_KEY",
            "anthropic": "SCICLAIMEVAL_ANTHROPIC_API_KEY",
            "google": "SCICLAIMEVAL_GOOGLE_API_KEY",
            "openrouter": "SCICLAIMEVAL_OPENROUTER_API_KEY",
            "grok": "SCICLAIMEVAL_GROK_API_KEY",
        }
        for field_name, env_var in env_map.items():
            if not getattr(self, field_name):
                val = os.environ.get(env_var, "") or os.environ.get(
                    f"{field_name.upper()}_API_KEY", ""
                )
                if val:
                    object.__setattr__(self, field_name, val)
        return self


class LocalModelConfig(BaseModel):
    tensor_parallel_size: int = 2
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 16384
    port: int = 8100


class PyTorchModelConfig(BaseModel):
    torch_dtype: str = "auto"
    device_map: str = "auto"
    trust_remote_code: bool = True
    max_memory: dict[int, str] | None = None
    attn_implementation: str | None = None


class OllamaConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 11434


class ModelConfig(BaseModel):
    model_config = {"protected_namespaces": ()}

    name: str
    provider: Literal["openai", "openai-batched", "anthropic", "google", "openrouter", "grok", "local", "ollama", "pytorch"]
    model_id: str
    enabled: bool = True
    reasoning: bool = False  # Set True for reasoning models (disables temperature)
    local: LocalModelConfig | None = None
    ollama: OllamaConfig | None = None
    pytorch: PyTorchModelConfig | None = None


class InferenceConfig(BaseModel):
    num_samples: int = 10
    temperature: float = 0.7
    max_tokens: int = 2048
    max_concurrency: int = 16
    rate_limit: int = 200  # Max API requests per minute (shared across backends)
    max_retries: int = 5
    retry_base_delay: float = 1.0
    batch_size: int = 4  # Batch size for PyTorch backends (tune per GPU VRAM)
    # Max requests (rows) per OpenAI Batch API submission. Smaller batches
    # finish faster and limit the blast radius if one stalls/expires; a single
    # run is split across as many batches as needed. Capped at OpenAI's 45K.
    openai_batch_max_requests: int = 100


class EvidenceConfig(BaseModel):
    use_table_ocr: bool = True
    ocr_cache_dir: str = "./cache/ocr"
    compute_figure_diffs: bool = True
    diff_ssim_threshold: float = 0.98


class PromptingConfig(BaseModel):
    strategy: Literal["joint_pair", "independent", "decomposition"] = "joint_pair"
    task2_strategy: Literal["direct", "dual_verify"] = "dual_verify"
    chain_of_thought: bool = True
    few_shot_k: int = 3
    # --- Task 2 dual_verify v2 knobs ---
    # When True (default), request token logprobs from backends that support
    # them and run the dual_verify pass at temperature=0, n=1 on those backends.
    task2_use_logprobs: bool = True
    # Log-odds threshold for the joint-logit decision. Samples with
    # |logit_diff| below this are tagged ambiguous.
    task2_tie_threshold: float = 1.0
    # When True (default), ambiguous samples are routed through the comparative
    # `direct` Task 2 prompt and the resulting prediction overrides the
    # joint-logit one.
    task2_escalate_on_tie: bool = True


class EnsembleConfig(BaseModel):
    method: Literal["majority_vote", "weighted_vote", "confidence_weighted"] = (
        "weighted_vote"
    )
    pair_consistency: bool = True


class CacheConfig(BaseModel):
    enabled: bool = True
    dir: str = "./cache"


class OutputConfig(BaseModel):
    dir: str = "./results"
    include_scores: bool = True


class Config(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    api_keys: APIKeysConfig = Field(default_factory=APIKeysConfig)
    models: list[ModelConfig] = Field(default_factory=list)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    prompting: PromptingConfig = Field(default_factory=PromptingConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @property
    def enabled_models(self) -> list[ModelConfig]:
        return [m for m in self.models if m.enabled]

    @property
    def data_root(self) -> Path:
        return Path(self.data.data_dir)

    @property
    def output_dir(self) -> Path:
        p = Path(self.output.dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | Path) -> Config:
    """Load and validate configuration from a YAML file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Config(**raw)
