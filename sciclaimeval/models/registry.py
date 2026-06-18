"""Model backend factory / registry.

Backends are imported lazily so the module can be loaded even when
specific API client libraries (openai, anthropic, google-genai) are
not installed.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from ..cache import _model_dir_name
from ..config import ModelConfig
from .base import VLMBackend

# Maps provider name → (module path relative to this package, class name)
_PROVIDER_MAP: dict[str, tuple[str, str]] = {
    "openai": (".openai_vlm", "OpenAIBackend"),
    "openai-batched": (".openai_batched_vlm", "OpenAIBatchedBackend"),
    "anthropic": (".anthropic_vlm", "AnthropicBackend"),
    "google": (".google_vlm", "GoogleBackend"),
    "openrouter": (".openai_vlm", "OpenAIBackend"),  # OpenAI-compatible API
    "grok": (".openai_vlm", "OpenAIBackend"),  # xAI Grok — OpenAI-compatible API
    "local": (".local_vlm", "LocalVLMBackend"),
    "ollama": (".ollama_vlm", "OllamaBackend"),
    "pytorch": (".pytorch_vlm", "PyTorchVLMBackend"),
}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROK_BASE_URL = "https://api.x.ai/v1"


def _import_backend(provider: str) -> type[VLMBackend]:
    """Lazily import and return the backend class for *provider*."""
    entry = _PROVIDER_MAP.get(provider)
    if entry is None:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Available: {list(_PROVIDER_MAP)}"
        )
    module_path, class_name = entry
    module = importlib.import_module(module_path, package=__package__)
    return getattr(module, class_name)


def get_backend(
    model_cfg: ModelConfig,
    api_key: str = "",
    *,
    max_retries: int = 5,
    retry_base_delay: float = 1.0,
    rate_limiter: Any = None,
    cache_dir: Path | str | None = None,
    batch_max_requests: int | None = None,
) -> VLMBackend:
    """Instantiate the appropriate backend for a model config entry."""
    cls = _import_backend(model_cfg.provider)

    kwargs: dict[str, Any] = {
        "model_name": model_cfg.name,
        "model_id": model_cfg.model_id,
        "max_retries": max_retries,
        "retry_base_delay": retry_base_delay,
    }

    if model_cfg.provider == "local":
        if model_cfg.local:
            kwargs["port"] = model_cfg.local.port
    elif model_cfg.provider == "ollama":
        from ..config import OllamaConfig
        ollama_cfg = model_cfg.ollama or OllamaConfig()
        kwargs["host"] = ollama_cfg.host
        kwargs["port"] = ollama_cfg.port
    elif model_cfg.provider == "pytorch":
        from ..config import PyTorchModelConfig
        pt_cfg = model_cfg.pytorch or PyTorchModelConfig()
        kwargs["torch_dtype"] = pt_cfg.torch_dtype
        kwargs["device_map"] = pt_cfg.device_map
        kwargs["trust_remote_code"] = pt_cfg.trust_remote_code
        kwargs["max_memory"] = pt_cfg.max_memory
        kwargs["attn_implementation"] = pt_cfg.attn_implementation
    else:
        kwargs["api_key"] = api_key

    if model_cfg.provider == "openrouter":
        kwargs["base_url"] = OPENROUTER_BASE_URL
    elif model_cfg.provider == "grok":
        kwargs["base_url"] = GROK_BASE_URL
    elif model_cfg.provider == "openai-batched":
        if cache_dir is None:
            raise ValueError(
                "openai-batched backend requires a cache_dir for batch state "
                "persistence; the pipeline should pass config.cache.dir."
            )
        kwargs["state_dir"] = (
            Path(cache_dir)
            / "openai_batches"
            / _model_dir_name(model_cfg.name, model_cfg.provider, model_cfg.model_id)
        )
        if batch_max_requests is not None:
            kwargs["max_requests_per_batch"] = batch_max_requests

    if model_cfg.reasoning:
        kwargs["reasoning"] = True

    if rate_limiter is not None:
        kwargs["rate_limiter"] = rate_limiter

    return cls(**kwargs)
