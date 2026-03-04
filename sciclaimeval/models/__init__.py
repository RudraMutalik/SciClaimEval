from .base import VLMBackend
from .parsing import parse_vlm_response

# Backends are imported lazily by the registry to avoid hard
# dependencies on API client libraries that may not be installed.
# Import them explicitly only when needed:
#   from sciclaimeval.models.openai_vlm import OpenAIBackend
#   from sciclaimeval.models.anthropic_vlm import AnthropicBackend
#   from sciclaimeval.models.google_vlm import GoogleBackend
#   from sciclaimeval.models.local_vlm import LocalVLMBackend
from .registry import get_backend
