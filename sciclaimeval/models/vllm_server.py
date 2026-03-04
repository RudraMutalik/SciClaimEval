"""Auto-launch and manage local vLLM OpenAI-compatible servers."""

from __future__ import annotations

import atexit
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..config import ModelConfig

logger = logging.getLogger(__name__)

# How long to wait for the server to become healthy
_HEALTH_TIMEOUT_S = 600  # 10 minutes (large VL models need time for encoder cache)
_HEALTH_POLL_INTERVAL_S = 5


@dataclass
class _ServerHandle:
    """Tracks a running vLLM server process."""

    model_id: str
    port: int
    process: subprocess.Popen[str]


class VLLMServerManager:
    """Manages the lifecycle of local vLLM servers.

    - Starts a vLLM OpenAI-compatible server for each local model.
    - Waits for the health endpoint to respond before returning.
    - Registers shutdown hooks to terminate servers on exit.
    """

    def __init__(self) -> None:
        self._servers: dict[int, _ServerHandle] = {}  # port -> handle
        atexit.register(self.shutdown_all)

    def ensure_running(self, model_cfg: ModelConfig) -> int:
        """Start a vLLM server for *model_cfg* if not already running.

        Returns the port the server is listening on.
        """
        if model_cfg.provider != "local":
            raise ValueError(f"Not a local model: {model_cfg.provider}")

        local = model_cfg.local
        if local is None:
            from ..config import LocalModelConfig
            local = LocalModelConfig()

        port = local.port

        # Already running on this port?
        if port in self._servers:
            handle = self._servers[port]
            if handle.process.poll() is None:
                logger.info(
                    "vLLM server for %s already running on port %d",
                    handle.model_id, port,
                )
                return port
            else:
                logger.warning(
                    "vLLM server on port %d exited unexpectedly, restarting...",
                    port,
                )
                del self._servers[port]

        # Check if something is already listening (user-started server)
        if self._is_healthy(port):
            logger.info(
                "Existing server detected on port %d, reusing it", port
            )
            self._servers[port] = _ServerHandle(
                model_id=model_cfg.model_id,
                port=port,
                process=subprocess.Popen(
                    [sys.executable, "-c", "pass"], stdout=subprocess.DEVNULL
                ),
            )
            return port

        # Verify vLLM is installed before attempting to launch
        self._check_vllm_available(model_cfg.model_id)

        # Launch vLLM server
        cmd = self._build_command(model_cfg.model_id, local)
        logger.info("Starting vLLM server: %s", " ".join(cmd))

        log_path = Path(f"vllm_server_{port}.log")
        err_path = Path(f"vllm_server_{port}.err")
        log_file = open(log_path, "w", encoding="utf-8")
        err_file = open(err_path, "w", encoding="utf-8")

        # Ensure child (and grandchild) processes flush output immediately
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=err_file,
            text=True,
            env=env,
        )

        self._servers[port] = _ServerHandle(
            model_id=model_cfg.model_id,
            port=port,
            process=process,
        )

        # Wait for health
        if not self._wait_for_healthy(port, process, timeout=_HEALTH_TIMEOUT_S):
            # Dump last few lines of log for debugging
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            del self._servers[port]
            log_file.close()
            err_file.close()

            tail = ""
            error_lines = ""
            stderr_content = ""
            try:
                full_log = log_path.read_text(encoding="utf-8")
                tail = full_log[-2000:]
                error_lines = self._extract_error_lines(full_log)
            except Exception:
                pass
            try:
                stderr_content = err_path.read_text(encoding="utf-8").strip()
            except Exception:
                pass

            parts = [
                f"vLLM server for {model_cfg.model_id} failed to start "
                f"on port {port} within {_HEALTH_TIMEOUT_S}s.",
            ]
            if stderr_content:
                parts.append(f"Stderr output:\n{stderr_content[-3000:]}")
            if error_lines:
                parts.append(f"Extracted errors from stdout:\n{error_lines}")
            parts.append(f"Log tail:\n{tail}")
            raise RuntimeError("\n".join(parts))

        logger.info(
            "vLLM server for %s is healthy on port %d",
            model_cfg.model_id, port,
        )
        return port

    def shutdown_all(self) -> None:
        """Terminate all managed vLLM server processes."""
        for port, handle in list(self._servers.items()):
            if handle.process.poll() is None:
                logger.info(
                    "Shutting down vLLM server on port %d (pid %d)",
                    port, handle.process.pid,
                )
                handle.process.terminate()
                try:
                    handle.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    handle.process.kill()
        self._servers.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_vllm_available(model_id: str) -> None:
        """Raise a clear error if vLLM is not installed or platform is unsupported."""
        import importlib.util
        if sys.platform == "win32":
            raise RuntimeError(
                f"Cannot auto-launch local model '{model_id}': "
                f"vLLM is not supported on Windows. "
                f"Either run on Linux with a GPU, or start the vLLM server "
                f"on a remote machine and point the config to its host/port."
            )
        if importlib.util.find_spec("vllm") is None:
            raise RuntimeError(
                f"Cannot auto-launch local model '{model_id}': "
                f"vLLM is not installed. Install it with: pip install vllm"
            )

    @staticmethod
    def _build_command(
        model_id: str,
        local: Any,
    ) -> list[str]:
        """Build the vLLM server launch command."""
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_id,
            "--port", str(local.port),
            "--tensor-parallel-size", str(local.tensor_parallel_size),
            "--gpu-memory-utilization", str(local.gpu_memory_utilization),
            "--max-model-len", str(local.max_model_len),
            "--trust-remote-code",
        ]
        return cmd

    @staticmethod
    def _is_healthy(port: int) -> bool:
        """Check if a server is responding on the given port."""
        try:
            resp = httpx.get(
                f"http://localhost:{port}/v1/models", timeout=5.0
            )
            return resp.status_code == 200
        except Exception:
            return False

    @classmethod
    def _wait_for_healthy(
        cls,
        port: int,
        process: subprocess.Popen[str],
        timeout: float = _HEALTH_TIMEOUT_S,
    ) -> bool:
        """Poll the health endpoint until the server responds or times out."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # Check if process died
            if process.poll() is not None:
                logger.error(
                    "vLLM server process exited with code %d",
                    process.returncode,
                )
                # Try to surface errors from the log immediately
                log_path = Path(f"vllm_server_{port}.log")
                err_path = Path(f"vllm_server_{port}.err")
                try:
                    stderr_text = err_path.read_text(encoding="utf-8").strip()
                    if stderr_text:
                        logger.error(
                            "vLLM stderr output:\n%s", stderr_text[-3000:]
                        )
                except Exception:
                    pass
                try:
                    full_log = log_path.read_text(encoding="utf-8")
                    errors = cls._extract_error_lines(full_log)
                    if errors:
                        logger.error(
                            "Errors from vLLM log:\n%s", errors
                        )
                except Exception:
                    pass
                return False

            if cls._is_healthy(port):
                return True

            logger.debug("Waiting for vLLM server on port %d...", port)
            time.sleep(_HEALTH_POLL_INTERVAL_S)

        return False

    @staticmethod
    def _extract_error_lines(log_text: str, max_chars: int = 5000) -> str:
        """Return lines from *log_text* that look like errors.

        This captures the root-cause messages from child processes
        (e.g. EngineCore) that would otherwise be lost when we only
        show the tail of the log.
        """
        # Match lines that are actual errors, not config dumps or warnings
        error_pattern = re.compile(
            r"("
            r"^\s*\w*Error[:\s]"        # e.g. RuntimeError: ...
            r"|^\s*Traceback "           # start of traceback
            r"|^\s*raise \w+Error"       # raise statement
            r"|CUDA error"              # CUDA errors
            r"|CUDA out of memory"      # OOM
            r"|out of memory"           # generic OOM
            r"|SIGKILL|SIGTERM"         # process killed
            r"|Killed"                  # OOM-killed
            r"|NCCL error"             # distributed errors
            r"|torch\.OutOfMemoryError" # PyTorch OOM
            r"|\bERROR\b"              # log-level ERROR
            r"|\bFATAL\b"             # log-level FATAL
            r")",
            re.IGNORECASE | re.MULTILINE,
        )
        # Skip lines that are just warnings about parameter names or config
        skip_pattern = re.compile(
            r"(WARNING|Initializing a V1 LLM engine.*with config:)",
            re.IGNORECASE,
        )

        lines = log_text.splitlines()
        hit_indices: set[int] = set()
        for i, line in enumerate(lines):
            if error_pattern.search(line) and not skip_pattern.search(line):
                # Include context: 1 line before, 2 lines after
                for j in range(max(0, i - 1), min(len(lines), i + 3)):
                    hit_indices.add(j)

        result: list[str] = []
        total = 0
        prev_idx = -2
        for idx in sorted(hit_indices):
            if idx > prev_idx + 1:
                result.append("---")
            result.append(lines[idx])
            total += len(lines[idx]) + 1
            prev_idx = idx
            if total >= max_chars:
                result.append("... (truncated)")
                break
        return "\n".join(result)
