"""Main pipeline orchestrator — ties all modules together."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, ProgressColumn, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.text import Text

from .cache import ResultCache
from .config import Config, ModelConfig
from .data.loader import DataLoader
from .data.pair_builder import PairBuilder
from .data.types import Claim, ClaimPair, SampleResult, TaskPrediction, VLMResponse
from .ensemble.aggregator import EnsembleAggregator
from .evaluation import evaluate_task1, evaluate_task2
from .evidence.context import ContextRouter
from .evidence.figure_diff import FigureDiff
from .evidence.table_ocr import TableOCR
from .models.base import VLMBackend
from .models.rate_limiter import AsyncRateLimiter
from .models.registry import get_backend
from .models.vllm_server import VLLMServerManager
from .prompts.strategies import PromptPayload, PromptStrategy
from .token_estimator import (
    DryRunReport, ModelTokenEstimate,
    count_text_tokens, _IMAGE_ESTIMATORS,
)

logger = logging.getLogger(__name__)
console = Console()


class ETATracker:
    """Tracks cached vs API completions to produce an accurate ETA.

    Cached results complete instantly and would distort a naïve time-remaining
    estimate.  This tracker only considers wall-clock time spent on actual API
    calls when projecting how long the remaining work will take.
    """

    def __init__(self, total: int) -> None:
        self.total = total
        self._api_start: float | None = None
        self._api_count = 0
        self._cached_count = 0

    def mark_cached(self, count: int = 1) -> None:
        self._cached_count += count

    def mark_api(self) -> None:
        if self._api_start is None:
            self._api_start = time.monotonic()
        self._api_count += 1

    @property
    def done(self) -> int:
        return self._cached_count + self._api_count

    @property
    def eta_seconds(self) -> float | None:
        remaining = self.total - self.done
        if remaining <= 0:
            return 0.0
        if self._api_count == 0 or self._api_start is None:
            return None
        elapsed = time.monotonic() - self._api_start
        avg_per_api = elapsed / self._api_count
        return remaining * avg_per_api


class ETAColumn(ProgressColumn):
    """Rich progress column that displays a cache-aware ETA."""

    def __init__(self, tracker: ETATracker) -> None:
        super().__init__()
        self.tracker = tracker

    def render(self, task: Any) -> Text:
        eta = self.tracker.eta_seconds
        if eta is None:
            return Text("ETA: --:--", style="cyan")
        if eta <= 0:
            return Text("ETA: 0:00", style="cyan")
        mins, secs = divmod(int(eta), 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return Text(f"ETA: {hours}:{mins:02d}:{secs:02d}", style="cyan")
        return Text(f"ETA: {mins}:{secs:02d}", style="cyan")


class Pipeline:
    """End-to-end SciClaimEval pipeline.

    1. Load data → 2. Build pairs → 3. Process evidence →
    4. Build prompts → 5. Query VLMs → 6. Aggregate → 7. Write output
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.loader = DataLoader(config)
        self.table_ocr = (
            TableOCR(
                cache_dir=config.evidence.ocr_cache_dir,
                data_root=self.loader.data_root,
            )
            if config.evidence.use_table_ocr
            else None
        )
        self.figure_diff = FigureDiff(
            ssim_threshold=config.evidence.diff_ssim_threshold
        )
        self.context_router = ContextRouter()
        self.strategy = PromptStrategy(
            strategy=config.prompting.strategy,
            chain_of_thought=config.prompting.chain_of_thought,
            table_ocr=self.table_ocr,
            figure_diff=self.figure_diff if config.evidence.compute_figure_diffs else None,
            context_router=self.context_router,
        )
        self.aggregator = EnsembleAggregator(
            method=config.ensemble.method,
            pair_consistency=config.ensemble.pair_consistency,
        )
        self.cache = ResultCache(
            config.cache.dir, enabled=config.cache.enabled,
        )
        self._rate_limiter = AsyncRateLimiter(
            max_per_minute=config.inference.rate_limit,
        )
        self._vllm_manager = VLLMServerManager()
        self._start_local_servers()
        self.backends: list[VLMBackend] = self._init_backends()
        # Map backend model_name → ModelConfig for cache key construction
        self._backend_configs: dict[str, ModelConfig] = {
            m.name: m for m in self.config.enabled_models
        }

    # ------------------------------------------------------------------
    # Local server management
    # ------------------------------------------------------------------

    def _start_local_servers(self) -> None:
        """Auto-start vLLM servers for any enabled local models."""
        local_models = [
            m for m in self.config.enabled_models if m.provider == "local"
        ]
        if not local_models:
            return

        console.print("[bold yellow]Starting local vLLM servers...[/bold yellow]")
        for mcfg in local_models:
            try:
                port = self._vllm_manager.ensure_running(mcfg)
                console.print(
                    f"  [green]✓[/green] {mcfg.name} ({mcfg.model_id}) → "
                    f"localhost:{port}"
                )
            except RuntimeError as e:
                console.print(
                    f"  [red]✗[/red] {mcfg.name} failed to start: {e}"
                )
                raise

    def shutdown_local_servers(self) -> None:
        """Shut down all managed vLLM servers."""
        self._vllm_manager.shutdown_all()

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------

    def _init_backends(self) -> list[VLMBackend]:
        backends: list[VLMBackend] = []
        api_key_map = {
            "openai": self.config.api_keys.openai,
            "openai-batched": self.config.api_keys.openai,
            "anthropic": self.config.api_keys.anthropic,
            "google": self.config.api_keys.google,
            "openrouter": self.config.api_keys.openrouter,
            "grok": self.config.api_keys.grok,
            "local": "",
            "ollama": "",
            "pytorch": "",
        }
        for mcfg in self.config.enabled_models:
            try:
                backend = get_backend(
                    mcfg,
                    api_key=api_key_map.get(mcfg.provider, ""),
                    max_retries=self.config.inference.max_retries,
                    retry_base_delay=self.config.inference.retry_base_delay,
                    rate_limiter=self._rate_limiter,
                    cache_dir=self.config.cache.dir,
                    batch_max_requests=self.config.inference.openai_batch_max_requests,
                )
                backends.append(backend)
                logger.info("Initialised backend: %s (%s)", mcfg.name, mcfg.provider)
            except Exception:
                logger.error("Failed to init backend %s", mcfg.name, exc_info=True)
        if not backends:
            raise RuntimeError(
                "No model backends could be initialised. "
                "Check your config and API keys."
            )
        return backends

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    async def run(self) -> dict[str, Any]:
        """Execute the full pipeline. Returns a summary dict."""
        summary: dict[str, Any] = {"task1": None, "task2": None}
        t0 = time.time()
        is_dev = self.config.data.split == "dev"

        if self.cache.enabled:
            console.print(f"[dim]Cache enabled → {self.cache.root}[/dim]")
        else:
            console.print("[dim]Cache disabled[/dim]")

        if 1 in self.config.task.subtasks:
            console.rule("[bold blue]Subtask 1: Claim Label Prediction")
            preds, claims, pairs, raw_results = await self._run_task1()
            out_path = self._write_predictions(preds, "task1_predictions.json")
            self._write_detailed_log(
                raw_results, preds, claims, "task1_detailed_log.json", id_field="claim_id",
            )
            summary["task1"] = {
                "num_predictions": len(preds),
                "output_file": str(out_path),
            }
            console.print(
                f"[green]Task 1 complete: {len(preds)} predictions → {out_path}"
            )
            if is_dev:
                metrics = evaluate_task1(preds, claims, pairs)
                summary["task1"]["metrics"] = metrics
                console.print()
                console.print("[bold cyan]Task 1 Evaluation (dev):[/bold cyan]")
                console.print(
                    f"  Accuracy:       {metrics['correct_claims']}/{metrics['total_claims']}"
                    f" = [bold]{metrics['correct_claims']/max(metrics['total_claims'],1):.1%}[/bold]"
                )
                console.print(
                    f"  Macro Precision: [bold]{metrics['precision']:.1%}[/bold]"
                )
                console.print(
                    f"  Macro Recall:    [bold]{metrics['recall']:.1%}[/bold]"
                )
                console.print(
                    f"  Macro F1:        [bold]{metrics['macro_f1']:.1%}[/bold]"
                )
                console.print(
                    f"  Pair Accuracy:   {metrics['correct_pairs']}/{metrics['total_pairs']}"
                    f" = [bold]{metrics['pair_accuracy']:.1%}[/bold]"
                )

        if 2 in self.config.task.subtasks:
            console.rule("[bold blue]Subtask 2: Claim Evidence Prediction")
            preds, claims_t2, raw_results_t2 = await self._run_task2()
            out_path = self._write_predictions(preds, "task2_predictions.json")
            self._write_detailed_log(
                raw_results_t2, preds, claims_t2, "task2_detailed_log.json", id_field="sample_id",
            )
            summary["task2"] = {
                "num_predictions": len(preds),
                "output_file": str(out_path),
            }
            console.print(
                f"[green]Task 2 complete: {len(preds)} predictions → {out_path}"
            )
            if is_dev:
                metrics = evaluate_task2(preds, claims_t2)
                summary["task2"]["metrics"] = metrics
                console.print()
                console.print("[bold cyan]Task 2 Evaluation (dev):[/bold cyan]")
                console.print(
                    f"  Accuracy: {metrics['correct']}/{metrics['total']}"
                    f" = [bold]{metrics['accuracy']:.1%}[/bold]"
                )

        elapsed = time.time() - t0
        summary["elapsed_seconds"] = round(elapsed, 1)
        console.rule("[bold green]Pipeline complete")
        console.print(f"Total time: {elapsed:.1f}s")
        return summary

    # ------------------------------------------------------------------
    # Task 1
    # ------------------------------------------------------------------

    async def _run_task1(
        self,
    ) -> tuple[list[TaskPrediction], list[Claim], list[ClaimPair], dict[str, SampleResult]]:
        claims = self.loader.load_task1()

        # Cache-aware limit: prefer uncached claims so new runs cover fresh data
        limit = self.config.data.limit
        if limit and limit < len(claims):
            pairs_all = PairBuilder.build_pairs_task1(claims)
            payloads_all = self.strategy.prepare_task1(pairs_all)
            cached_ids = self._fully_cached_claim_ids(payloads_all)
            uncached = [c for c in claims if c.claim_id not in cached_ids]
            cached = [c for c in claims if c.claim_id in cached_ids]
            claims = (uncached + cached)[:limit]
            n_uncached = min(len(uncached), limit)
            console.print(
                f"  [yellow]Limit: {limit} claims "
                f"({n_uncached} uncached, {limit - n_uncached} cached)[/yellow]"
            )

        pairs = PairBuilder.build_pairs_task1(claims)
        payloads = self.strategy.prepare_task1(pairs)
        console.print(f"  Claims: {len(claims)}  |  Pairs: {len(pairs)}  |  Payloads: {len(payloads)}")

        if self.config.prompting.strategy == "joint_pair":
            preds, raw = await self._run_task1_joint(payloads, pairs)
        elif self.config.prompting.strategy == "decomposition":
            preds, raw = await self._run_task1_decomposition(payloads, pairs)
        else:
            preds, raw = await self._run_task1_independent(payloads, pairs)
        return preds, claims, pairs, raw

    async def _run_task1_independent(
        self, payloads: list[PromptPayload], pairs: list[ClaimPair]
    ) -> tuple[list[TaskPrediction], dict[str, SampleResult]]:
        all_results: dict[str, SampleResult] = {}
        n = self.config.inference.num_samples
        n_backends = len(self.backends)
        total_gens = len(payloads) * n * n_backends
        eta = ETATracker(total_gens)

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), ETAColumn(eta), console=console,
        ) as progress:
            task = progress.add_task("Task 1 (independent)", total=total_gens)

            def advance_api() -> None:
                eta.mark_api()
                progress.advance(task)

            def advance_cached() -> None:
                eta.mark_cached()
                progress.advance(task)

            batching_backends = [b for b in self.backends if b.supports_batching]
            api_backends = [b for b in self.backends if not b.supports_batching]

            # --- Batching backends: chunk payloads and call query_batch ---
            for backend in batching_backends:
                # Filter out fully-cached payloads
                uncached_payloads: list[PromptPayload] = []
                for payload in payloads:
                    cached = self._cache_lookup_for_backend(backend, payload)
                    if cached is not None and len(cached) >= n:
                        cid = payload.claim_ids[0]
                        if cid not in all_results:
                            all_results[cid] = SampleResult(claim_id=cid)
                        all_results[cid].responses.extend(cached[:n])
                        for _ in range(n):
                            advance_cached()
                    else:
                        uncached_payloads.append(payload)

                batch_size = backend.preferred_batch_size or self.config.inference.batch_size
                for i in range(0, len(uncached_payloads), batch_size):
                    chunk = uncached_payloads[i:i + batch_size]
                    prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                    batch_responses = await backend.query_batch(
                        prompts,
                        temperature=self.config.inference.temperature,
                        max_tokens=self.config.inference.max_tokens,
                        n=n,
                        on_sample_done=advance_api,
                    )
                    for payload, responses in zip(chunk, batch_responses):
                        self._cache_store_for_backend(backend, payload, responses)
                        cid = payload.claim_ids[0]
                        if cid not in all_results:
                            all_results[cid] = SampleResult(claim_id=cid)
                        all_results[cid].responses.extend(responses)

            # --- API backends: concurrent per-payload dispatch ---
            if api_backends:
                sem = asyncio.Semaphore(self.config.inference.max_concurrency)

                async def _process(payload: PromptPayload) -> None:
                    async with sem:
                        claim_id = payload.claim_ids[0]
                        responses = await self._query_backends(
                            api_backends, payload,
                            on_sample_done=advance_api,
                            on_cached_done=advance_cached,
                        )
                        if claim_id not in all_results:
                            all_results[claim_id] = SampleResult(claim_id=claim_id)
                        all_results[claim_id].responses.extend(responses)

                await asyncio.gather(*[_process(p) for p in payloads])

        return self.aggregator.aggregate_task1(all_results, pairs), all_results

    async def _run_task1_joint(
        self, payloads: list[PromptPayload], pairs: list[ClaimPair]
    ) -> tuple[list[TaskPrediction], dict[str, SampleResult]]:
        joint_results: dict[tuple[str, str], SampleResult] = {}
        independent_results: dict[str, SampleResult] = {}
        n = self.config.inference.num_samples
        n_backends = len(self.backends)
        total_gens = len(payloads) * n * n_backends

        def _store(payload: PromptPayload, responses: list[VLMResponse]) -> None:
            if len(payload.claim_ids) == 2:
                key = (payload.claim_ids[0], payload.claim_ids[1])
                if key not in joint_results:
                    joint_results[key] = SampleResult(claim_id=f"{key[0]}|{key[1]}")
                joint_results[key].responses.extend(responses)
            else:
                cid = payload.claim_ids[0]
                if cid not in independent_results:
                    independent_results[cid] = SampleResult(claim_id=cid)
                independent_results[cid].responses.extend(responses)

        eta = ETATracker(total_gens)

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), ETAColumn(eta), console=console,
        ) as progress:
            task = progress.add_task("Task 1 (joint pair)", total=total_gens)

            def advance_api() -> None:
                eta.mark_api()
                progress.advance(task)

            def advance_cached() -> None:
                eta.mark_cached()
                progress.advance(task)

            batching_backends = [b for b in self.backends if b.supports_batching]
            api_backends = [b for b in self.backends if not b.supports_batching]

            # --- Batching backends ---
            for backend in batching_backends:
                uncached_payloads: list[PromptPayload] = []
                for payload in payloads:
                    cached = self._cache_lookup_for_backend(backend, payload)
                    if cached is not None and len(cached) >= n:
                        _store(payload, cached[:n])
                        for _ in range(n):
                            advance_cached()
                    else:
                        uncached_payloads.append(payload)

                batch_size = backend.preferred_batch_size or self.config.inference.batch_size
                for i in range(0, len(uncached_payloads), batch_size):
                    chunk = uncached_payloads[i:i + batch_size]
                    prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                    batch_responses = await backend.query_batch(
                        prompts,
                        temperature=self.config.inference.temperature,
                        max_tokens=self.config.inference.max_tokens,
                        n=n,
                        on_sample_done=advance_api,
                    )
                    for payload, responses in zip(chunk, batch_responses):
                        self._cache_store_for_backend(backend, payload, responses)
                        _store(payload, responses)

            # --- API backends ---
            if api_backends:
                sem = asyncio.Semaphore(self.config.inference.max_concurrency)

                async def _process(payload: PromptPayload) -> None:
                    async with sem:
                        responses = await self._query_backends(
                            api_backends, payload,
                            on_sample_done=advance_api,
                            on_cached_done=advance_cached,
                        )
                        _store(payload, responses)

                await asyncio.gather(*[_process(p) for p in payloads])

        # Split joint results into per-claim results
        per_claim = self.aggregator.split_joint_pair_results(joint_results)
        per_claim.update(independent_results)

        return self.aggregator.aggregate_task1(per_claim, pairs), per_claim

    async def _run_task1_decomposition(
        self, payloads: list[PromptPayload], pairs: list[ClaimPair]
    ) -> tuple[list[TaskPrediction], dict[str, SampleResult]]:
        """Decomposition runs in two phases:
        1. Parse evidence (get detailed description)
        2. Verify claim against parsed evidence
        """
        # Separate parse and verify payloads (alternating)
        parse_payloads = payloads[0::2]
        verify_payloads = payloads[1::2]

        all_results: dict[str, SampleResult] = {}
        sem = asyncio.Semaphore(self.config.inference.max_concurrency)

        n = self.config.inference.num_samples
        n_backends = len(self.backends)
        # Each claim: 1 parse generation + n*backends verify generations
        total_gens = len(parse_payloads) * (1 + n * n_backends)

        eta = ETATracker(total_gens)

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), ETAColumn(eta), console=console,
        ) as progress:
            task = progress.add_task(
                "Task 1 (decomposition)", total=total_gens
            )

            def advance_api() -> None:
                eta.mark_api()
                progress.advance(task)

            def advance_cached() -> None:
                eta.mark_cached()
                progress.advance(task)

            async def _process(parse_p: PromptPayload, verify_p: PromptPayload) -> None:
                async with sem:
                    claim_id = parse_p.claim_ids[0]
                    # Step 1: parse evidence (use first backend only for speed)
                    backend = self.backends[0]
                    parse_responses = await backend.query(
                        parse_p.text_prompt,
                        parse_p.images_b64,
                        temperature=0.3,
                        max_tokens=self.config.inference.max_tokens,
                        n=1,
                        on_sample_done=advance_api,
                    )
                    parsed_evidence = (
                        parse_responses[0].raw_response if parse_responses else ""
                    )

                    # Step 2: fill placeholder and verify
                    filled_prompt = verify_p.text_prompt.replace(
                        "{PARSED_EVIDENCE_PLACEHOLDER}", parsed_evidence
                    )
                    verify_p_filled = PromptPayload(
                        text_prompt=filled_prompt,
                        images_b64=verify_p.images_b64,
                        claim_ids=verify_p.claim_ids,
                        task=1,
                    )

                    responses = await self._query_all_backends(
                        verify_p_filled,
                        on_sample_done=advance_api,
                        on_cached_done=advance_cached,
                    )
                    if claim_id not in all_results:
                        all_results[claim_id] = SampleResult(claim_id=claim_id)
                    all_results[claim_id].responses.extend(responses)

            await asyncio.gather(
                *[_process(pp, vp) for pp, vp in zip(parse_payloads, verify_payloads)]
            )

        return self.aggregator.aggregate_task1(all_results, pairs), all_results

    # ------------------------------------------------------------------
    # Task 2
    # ------------------------------------------------------------------

    async def _run_task2(
        self,
    ) -> tuple[list[TaskPrediction], list[Claim], dict[str, SampleResult]]:
        claims = self.loader.load_task2()
        task2_strategy = self.config.prompting.task2_strategy

        # Cache-aware limit: prefer uncached samples
        limit = self.config.data.limit
        if limit and limit < len(claims):
            payloads_all = self.strategy.prepare_task2(
                claims, task2_strategy=task2_strategy,
            )
            cached_ids = self._fully_cached_claim_ids(payloads_all)
            uncached = [c for c in claims if c.sample_id not in cached_ids]
            cached_claims = [c for c in claims if c.sample_id in cached_ids]
            claims = (uncached + cached_claims)[:limit]
            n_uncached = min(len(uncached), limit)
            console.print(
                f"  [yellow]Limit: {limit} samples "
                f"({n_uncached} uncached, {limit - n_uncached} cached)[/yellow]"
            )

        if task2_strategy == "dual_verify":
            return await self._run_task2_dual_verify(claims)

        payloads = self.strategy.prepare_task2(claims)
        console.print(f"  Claims: {len(claims)}  |  Payloads: {len(payloads)}")

        all_results: dict[str, SampleResult] = {}
        n = self.config.inference.num_samples
        n_backends = len(self.backends)
        total_gens = len(payloads) * n * n_backends

        eta = ETATracker(total_gens)

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), ETAColumn(eta), console=console,
        ) as progress:
            task = progress.add_task("Task 2", total=total_gens)

            def advance_api() -> None:
                eta.mark_api()
                progress.advance(task)

            def advance_cached() -> None:
                eta.mark_cached()
                progress.advance(task)

            batching_backends = [b for b in self.backends if b.supports_batching]
            api_backends = [b for b in self.backends if not b.supports_batching]

            # --- Batching backends ---
            for backend in batching_backends:
                uncached_payloads: list[PromptPayload] = []
                for payload in payloads:
                    cached = self._cache_lookup_for_backend(backend, payload)
                    if cached is not None and len(cached) >= n:
                        sid = payload.claim_ids[0]
                        if sid not in all_results:
                            all_results[sid] = SampleResult(claim_id=sid)
                        all_results[sid].responses.extend(cached[:n])
                        for _ in range(n):
                            advance_cached()
                    else:
                        uncached_payloads.append(payload)

                batch_size = backend.preferred_batch_size or self.config.inference.batch_size
                for i in range(0, len(uncached_payloads), batch_size):
                    chunk = uncached_payloads[i:i + batch_size]
                    prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                    batch_responses = await backend.query_batch(
                        prompts,
                        temperature=self.config.inference.temperature,
                        max_tokens=self.config.inference.max_tokens,
                        n=n,
                        on_sample_done=advance_api,
                    )
                    for payload, responses in zip(chunk, batch_responses):
                        self._cache_store_for_backend(backend, payload, responses)
                        sid = payload.claim_ids[0]
                        if sid not in all_results:
                            all_results[sid] = SampleResult(claim_id=sid)
                        all_results[sid].responses.extend(responses)

            # --- API backends ---
            if api_backends:
                sem = asyncio.Semaphore(self.config.inference.max_concurrency)

                async def _process(payload: PromptPayload) -> None:
                    async with sem:
                        sample_id = payload.claim_ids[0]
                        responses = await self._query_backends(
                            api_backends, payload,
                            on_sample_done=advance_api,
                            on_cached_done=advance_cached,
                        )
                        if sample_id not in all_results:
                            all_results[sample_id] = SampleResult(claim_id=sample_id)
                        all_results[sample_id].responses.extend(responses)

                await asyncio.gather(*[_process(p) for p in payloads])

        return self.aggregator.aggregate_task2(all_results), claims, all_results

    async def _run_task2_dual_verify(
        self, claims: list[Claim],
    ) -> tuple[list[TaskPrediction], list[Claim], dict[str, SampleResult]]:
        """Task 2 via dual_verify v2.

        Each evidence image is independently verified against the claim using
        the Task-1 template.  When ``task2_use_logprobs`` is set and a backend
        exposes token logprobs (OpenAI-family, vLLM), that backend runs at
        ``temperature=0, n=1`` and returns a continuous ``p_supported`` per
        response; otherwise it falls back to Laplace-smoothed vote share over
        ``inference.num_samples`` parsed labels.  The joint log-odds across
        backends decides evi_1 vs evi_2.  Samples whose ``|logit_diff|`` falls
        below ``task2_tie_threshold`` are routed to the comparative ``direct``
        Task 2 prompt when ``task2_escalate_on_tie`` is set.
        """
        cfg = self.config
        prompting_cfg = cfg.prompting

        payloads = self.strategy.prepare_task2(
            claims, task2_strategy="dual_verify",
        )

        console.print(
            f"  Claims: {len(claims)}  |  "
            f"Sub-payloads: {len(payloads)} "
            f"({len([p for p in payloads if p.sub_id == 'evi1'])} evi1 "
            f"+ {len([p for p in payloads if p.sub_id == 'evi2'])} evi2)"
        )

        # Per-backend (temperature, n, want_lp) overrides.  Logprob-capable
        # backends collapse to T=0/n=1 since one logprob-rich response carries
        # more signal than n binary votes at T=0.7.
        backend_plans: list[dict[str, Any]] = []
        any_lp = False
        for b in self.backends:
            use_lp = (
                prompting_cfg.task2_use_logprobs
                and getattr(b, "supports_logprobs", False)
            )
            backend_plans.append({
                "backend": b,
                "use_lp": use_lp,
                "temperature": 0.0 if use_lp else cfg.inference.temperature,
                "n": 1 if use_lp else cfg.inference.num_samples,
            })
            any_lp = any_lp or use_lp

        if any_lp:
            lp_names = [p["backend"].model_name for p in backend_plans if p["use_lp"]]
            console.print(
                f"  [dim]Logprob path enabled for: {', '.join(lp_names)} (T=0, n=1)[/dim]"
            )

        evi1_results: dict[str, SampleResult] = {}
        evi2_results: dict[str, SampleResult] = {}

        def _target_dict(payload: PromptPayload) -> dict[str, SampleResult]:
            return evi1_results if payload.sub_id == "evi1" else evi2_results

        def _store(payload: PromptPayload, responses: list[VLMResponse]) -> None:
            target = _target_dict(payload)
            sid = payload.claim_ids[0]
            if sid not in target:
                target[sid] = SampleResult(claim_id=sid)
            target[sid].responses.extend(responses)

        total_gens = sum(len(payloads) * plan["n"] for plan in backend_plans)
        eta = ETATracker(total_gens)

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), ETAColumn(eta), console=console,
        ) as progress:
            task = progress.add_task("Task 2 (dual verify)", total=total_gens)

            def advance_api() -> None:
                eta.mark_api()
                progress.advance(task)

            def advance_cached() -> None:
                eta.mark_cached()
                progress.advance(task)

            for plan in backend_plans:
                backend = plan["backend"]
                use_lp = plan["use_lp"]
                temp = plan["temperature"]
                n_b = plan["n"]

                if backend.supports_batching:
                    uncached_payloads: list[PromptPayload] = []
                    for payload in payloads:
                        cached = self._cache_lookup_for_backend(
                            backend, payload, with_logprobs=use_lp,
                        )
                        if cached is not None and len(cached) >= n_b:
                            _store(payload, cached[:n_b])
                            for _ in range(n_b):
                                advance_cached()
                        else:
                            uncached_payloads.append(payload)

                    batch_size = backend.preferred_batch_size or cfg.inference.batch_size
                    for i in range(0, len(uncached_payloads), batch_size):
                        chunk = uncached_payloads[i:i + batch_size]
                        prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                        batch_responses = await backend.query_batch(
                            prompts,
                            temperature=temp,
                            max_tokens=cfg.inference.max_tokens,
                            n=n_b,
                            on_sample_done=advance_api,
                            request_logprobs=use_lp,
                        )
                        for payload, responses in zip(chunk, batch_responses):
                            self._cache_store_for_backend(
                                backend, payload, responses, with_logprobs=use_lp,
                            )
                            _store(payload, responses)
                else:
                    sem = asyncio.Semaphore(cfg.inference.max_concurrency)

                    async def _process_one(
                        payload: PromptPayload,
                        b: VLMBackend = backend,
                        ulp: bool = use_lp,
                        t: float = temp,
                        n_target: int = n_b,
                    ) -> None:
                        async with sem:
                            cached = self._cache_lookup_for_backend(
                                b, payload, with_logprobs=ulp,
                            )
                            if cached is not None and len(cached) >= n_target:
                                for _ in range(n_target):
                                    advance_cached()
                                _store(payload, cached[:n_target])
                                return
                            need = n_target - (len(cached) if cached else 0)
                            try:
                                responses = await b.query(
                                    payload.text_prompt,
                                    payload.images_b64,
                                    temperature=t,
                                    max_tokens=cfg.inference.max_tokens,
                                    n=need,
                                    on_sample_done=advance_api,
                                    request_logprobs=ulp,
                                )
                            except Exception:
                                logger.error(
                                    "Backend %s failed on dual_verify payload %s",
                                    b.model_name, payload.claim_ids, exc_info=True,
                                )
                                if cached:
                                    _store(payload, cached[:n_target])
                                return
                            all_responses = (cached or []) + responses
                            self._cache_store_for_backend(
                                b, payload, all_responses, with_logprobs=ulp,
                            )
                            if cached:
                                for _ in range(len(cached)):
                                    advance_cached()
                            _store(payload, all_responses[:n_target])

                    await asyncio.gather(*[_process_one(p) for p in payloads])

        # ----- Joint-logit aggregation -----
        preds, ambiguous_ids = self.aggregator.aggregate_task2_from_dual_verify(
            evi1_results, evi2_results,
            tie_threshold=prompting_cfg.task2_tie_threshold,
        )
        console.print(
            f"  [dim]Joint-logit decided {len(preds) - len(ambiguous_ids)}/{len(preds)} "
            f"samples; {len(ambiguous_ids)} ambiguous (|logit_diff| < "
            f"{prompting_cfg.task2_tie_threshold}).[/dim]"
        )

        # ----- Escalation: direct comparative prompt for ambiguous samples -----
        direct_results: dict[str, SampleResult] = {}
        if prompting_cfg.task2_escalate_on_tie and ambiguous_ids:
            amb_set = set(ambiguous_ids)
            ambiguous_claims = [
                c for c in claims if (c.sample_id or c.claim_id) in amb_set
            ]
            if ambiguous_claims:
                console.print(
                    f"  [yellow]Escalating {len(ambiguous_claims)} ambiguous sample(s) "
                    f"→ direct comparative prompt[/yellow]"
                )
                direct_payloads = self.strategy.prepare_task2(
                    ambiguous_claims, task2_strategy="direct",
                )
                n_d = cfg.inference.num_samples
                total_d = len(direct_payloads) * n_d * len(self.backends)
                eta2 = ETATracker(total_d)

                def _store_direct(
                    payload: PromptPayload, responses: list[VLMResponse],
                ) -> None:
                    sid = payload.claim_ids[0]
                    if sid not in direct_results:
                        direct_results[sid] = SampleResult(claim_id=sid)
                    direct_results[sid].responses.extend(responses)

                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TextColumn("{task.completed}/{task.total}"),
                    TimeElapsedColumn(),
                    ETAColumn(eta2),
                    console=console,
                ) as progress2:
                    task2_id = progress2.add_task(
                        "Task 2 (escalation)", total=total_d,
                    )

                    def adv_api2() -> None:
                        eta2.mark_api()
                        progress2.advance(task2_id)

                    def adv_cached2() -> None:
                        eta2.mark_cached()
                        progress2.advance(task2_id)

                    batching_backends_e = [
                        b for b in self.backends if b.supports_batching
                    ]
                    api_backends_e = [
                        b for b in self.backends if not b.supports_batching
                    ]

                    # Batching backends — pack all ambiguous payloads into
                    # one query_batch() call per backend so the OpenAI Batch
                    # API submits a single multi-row batch, not N single-row
                    # batches.
                    for backend in batching_backends_e:
                        uncached_payloads_e: list[PromptPayload] = []
                        for payload in direct_payloads:
                            cached = self._cache_lookup_for_backend(backend, payload)
                            if cached is not None and len(cached) >= n_d:
                                _store_direct(payload, cached[:n_d])
                                for _ in range(n_d):
                                    adv_cached2()
                            else:
                                uncached_payloads_e.append(payload)

                        batch_size = (
                            backend.preferred_batch_size or cfg.inference.batch_size
                        )
                        for i in range(0, len(uncached_payloads_e), batch_size):
                            chunk = uncached_payloads_e[i:i + batch_size]
                            prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                            batch_responses = await backend.query_batch(
                                prompts,
                                temperature=cfg.inference.temperature,
                                max_tokens=cfg.inference.max_tokens,
                                n=n_d,
                                on_sample_done=adv_api2,
                            )
                            for payload, responses in zip(chunk, batch_responses):
                                self._cache_store_for_backend(
                                    backend, payload, responses,
                                )
                                _store_direct(payload, responses)

                    # API backends — per-payload concurrent dispatch through
                    # the existing self-consistency machinery.
                    if api_backends_e:
                        sem2 = asyncio.Semaphore(cfg.inference.max_concurrency)

                        async def _escalate_one(payload: PromptPayload) -> None:
                            async with sem2:
                                responses = await self._query_backends(
                                    api_backends_e, payload,
                                    on_sample_done=adv_api2,
                                    on_cached_done=adv_cached2,
                                )
                                _store_direct(payload, responses)

                        await asyncio.gather(
                            *[_escalate_one(p) for p in direct_payloads]
                        )

                direct_preds = self.aggregator.aggregate_task2(direct_results)
                override = {p.id_value: p for p in direct_preds}
                preds = [override.get(p.id_value, p) for p in preds]

        # ----- Merge results for the detailed log -----
        merged_results: dict[str, SampleResult] = {}
        all_ids = set(evi1_results) | set(evi2_results) | set(direct_results)
        for sid in all_ids:
            merged_results[sid] = SampleResult(claim_id=sid)
            for tag, src in [("evi1", evi1_results), ("evi2", evi2_results)]:
                if sid in src:
                    for r in src[sid].responses:
                        merged_results[sid].responses.append(VLMResponse(
                            model_name=r.model_name,
                            predicted_label=f"{tag}:{r.predicted_label}",
                            confidence=r.confidence,
                            reasoning=r.reasoning,
                            raw_response=r.raw_response,
                            token_logprobs=r.token_logprobs,
                        ))
            if sid in direct_results:
                for r in direct_results[sid].responses:
                    merged_results[sid].responses.append(VLMResponse(
                        model_name=r.model_name,
                        predicted_label=f"direct:{r.predicted_label}",
                        confidence=r.confidence,
                        reasoning=r.reasoning,
                        raw_response=r.raw_response,
                        token_logprobs=r.token_logprobs,
                    ))

        return preds, claims, merged_results

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    async def _query_all_backends(
        self,
        payload: PromptPayload,
        on_sample_done: Callable[[], None] | None = None,
        on_cached_done: Callable[[], None] | None = None,
    ) -> list[VLMResponse]:
        """Query all enabled backends with self-consistency sampling."""
        return await self._query_backends(
            self.backends, payload,
            on_sample_done=on_sample_done,
            on_cached_done=on_cached_done,
        )

    def _fully_cached_claim_ids(
        self, payloads: list[PromptPayload],
    ) -> set[str]:
        """Return claim IDs where every enabled backend has a full cache hit.

        A payload is "fully cached" when all backends have >= num_samples
        cached responses for it.  For joint-pair payloads, all contained
        claim IDs are returned.
        """
        n = self.config.inference.num_samples
        fully_cached: set[str] = set()
        for payload in payloads:
            all_hit = True
            for backend in self.backends:
                cached = self._cache_lookup_for_backend(backend, payload)
                if cached is None or len(cached) < n:
                    all_hit = False
                    break
            if all_hit:
                fully_cached.update(payload.claim_ids)
        return fully_cached

    def _cache_lookup_for_backend(
        self,
        backend: VLMBackend,
        payload: PromptPayload,
        *,
        with_logprobs: bool = False,
    ) -> list[VLMResponse] | None:
        """Check cache for a single backend + payload combination."""
        mcfg = self._backend_configs.get(backend.model_name)
        if mcfg is None:
            return None
        # For joint payloads, use the combined claim_id as cache key
        cache_claim_id = "|".join(payload.claim_ids)
        return self.cache.lookup(
            task=payload.task,
            model_name=mcfg.name,
            provider=mcfg.provider,
            model_id=mcfg.model_id,
            claim_id=cache_claim_id,
            text_prompt=payload.text_prompt,
            images_b64=payload.images_b64,
            with_logprobs=with_logprobs,
        )

    def _cache_store_for_backend(
        self,
        backend: VLMBackend,
        payload: PromptPayload,
        responses: list[VLMResponse],
        *,
        with_logprobs: bool = False,
    ) -> None:
        """Write responses to cache for a single backend + payload."""
        mcfg = self._backend_configs.get(backend.model_name)
        if mcfg is None:
            return
        cache_claim_id = "|".join(payload.claim_ids)
        self.cache.store(
            task=payload.task,
            model_name=mcfg.name,
            provider=mcfg.provider,
            model_id=mcfg.model_id,
            claim_id=cache_claim_id,
            text_prompt=payload.text_prompt,
            images_b64=payload.images_b64,
            responses=responses,
            with_logprobs=with_logprobs,
        )

    async def _query_backends(
        self,
        backends: list[VLMBackend],
        payload: PromptPayload,
        on_sample_done: Callable[[], None] | None = None,
        on_cached_done: Callable[[], None] | None = None,
    ) -> list[VLMResponse]:
        """Query a specific list of backends with self-consistency sampling.

        Cached results are returned immediately; only uncached backends are queried.
        *on_sample_done* fires for each API completion; *on_cached_done* fires
        for each result served from cache (falls back to *on_sample_done*).
        """
        n = self.config.inference.num_samples
        _cached_cb = on_cached_done or on_sample_done

        async def _query_backend(backend: VLMBackend) -> list[VLMResponse]:
            # --- Cache check ---
            cached = self._cache_lookup_for_backend(backend, payload)
            if cached is not None and len(cached) >= n:
                # Advance progress for the skipped generations
                if _cached_cb:
                    for _ in range(n):
                        _cached_cb()
                return cached[:n]

            try:
                need = n - (len(cached) if cached else 0)
                responses = await backend.query(
                    payload.text_prompt,
                    payload.images_b64,
                    temperature=self.config.inference.temperature,
                    max_tokens=self.config.inference.max_tokens,
                    n=need,
                    on_sample_done=on_sample_done,
                )
                # Merge with any partial cache and store
                all_responses = (cached or []) + responses
                self._cache_store_for_backend(backend, payload, all_responses)
                # Advance progress for cached portion
                if cached and _cached_cb:
                    for _ in range(len(cached)):
                        _cached_cb()
                return all_responses[:n]
            except Exception:
                logger.error(
                    "Backend %s failed for payload %s",
                    backend.model_name,
                    payload.claim_ids,
                    exc_info=True,
                )
                # Return partial cache if available
                return (cached or [])[:n] if cached else []

        tasks = [_query_backend(b) for b in backends]
        results = await asyncio.gather(*tasks)
        flat: list[VLMResponse] = []
        for r in results:
            flat.extend(r)
        return flat

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _write_predictions(
        self, predictions: list[TaskPrediction], filename: str
    ) -> Path:
        out_dir = self.config.output_dir
        out_path = out_dir / filename
        data = [p.to_submission_dict() for p in predictions]
        if not self.config.output.include_scores:
            for d in data:
                d.pop("score", None)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return out_path

    def _write_detailed_log(
        self,
        raw_results: dict[str, SampleResult],
        predictions: list[TaskPrediction],
        claims: list[Claim],
        filename: str,
        *,
        id_field: str = "claim_id",
    ) -> Path:
        """Write a detailed log with every raw VLM response per sample.

        Each entry contains:
          - id, gold_label, final_pred_label
          - Per-model raw responses with predicted_label, confidence, reasoning
        """
        out_dir = self.config.output_dir
        out_path = out_dir / filename

        # Build lookups
        pred_map: dict[str, str] = {}
        score_map: dict[str, float | None] = {}
        for p in predictions:
            pred_map[p.id_value] = p.pred_label
            score_map[p.id_value] = p.score

        gold_map: dict[str, str] = {}
        for c in claims:
            key = c.claim_id if id_field == "claim_id" else c.sample_id
            if key and c.label:
                gold_map[key] = c.label

        log_entries: list[dict] = []
        for sample_id, result in raw_results.items():
            entry: dict = {
                id_field: sample_id,
                "gold_label": gold_map.get(sample_id, ""),
                "final_pred_label": pred_map.get(sample_id, ""),
                "ensemble_score": score_map.get(sample_id),
                "num_responses": len(result.responses),
                "responses": [],
            }
            for resp in result.responses:
                rec: dict[str, Any] = {
                    "model": resp.model_name,
                    "predicted_label": resp.predicted_label,
                    "confidence": resp.confidence,
                    "reasoning": resp.reasoning,
                    "raw_response": resp.raw_response,
                }
                if resp.token_logprobs is not None:
                    rec["token_logprobs"] = resp.token_logprobs
                entry["responses"].append(rec)
            log_entries.append(entry)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(log_entries, f, indent=2, ensure_ascii=False)

        console.print(f"[dim]Detailed log → {out_path}[/dim]")
        return out_path

    # ------------------------------------------------------------------
    # Dry run
    # ------------------------------------------------------------------

    async def dry_run(self) -> DryRunReport:
        """Build all payloads, estimate tokens, and print a summary.

        No API calls are made.
        """
        from rich.table import Table

        report = DryRunReport()
        n_samples = self.config.inference.num_samples
        max_output = self.config.inference.max_tokens
        strategy = self.config.prompting.strategy

        for task_num in self.config.task.subtasks:
            if task_num == 1:
                console.rule("[bold blue]Subtask 1: Claim Label Prediction (dry run)")
                claims = self.loader.load_task1()
                limit = self.config.data.limit
                if limit and limit < len(claims):
                    claims = claims[:limit]
                pairs = PairBuilder.build_pairs_task1(claims)
                payloads = self.strategy.prepare_task1(pairs)
                console.print(
                    f"  Claims: {len(claims)}  |  Pairs: {len(pairs)}"
                    f"  |  Payloads: {len(payloads)}"
                )
                # Decomposition: alternating parse/verify = 2 API rounds per claim
                if strategy == "decomposition":
                    effective_payloads = len(payloads)  # already doubled
                else:
                    effective_payloads = len(payloads)
            else:
                console.rule("[bold blue]Subtask 2: Claim Evidence Prediction (dry run)")
                claims = self.loader.load_task2()
                limit = self.config.data.limit
                if limit and limit < len(claims):
                    claims = claims[:limit]
                payloads = self.strategy.prepare_task2(
                    claims, task2_strategy=self.config.prompting.task2_strategy,
                )
                console.print(
                    f"  Claims: {len(claims)}  |  Payloads: {len(payloads)}"
                    f"  |  Strategy: {self.config.prompting.task2_strategy}"
                )

            for mcfg in self.config.enabled_models:
                img_estimator = _IMAGE_ESTIMATORS.get(
                    mcfg.provider, _IMAGE_ESTIMATORS["openai"]
                )
                est = ModelTokenEstimate(
                    model_name=mcfg.name,
                    provider=mcfg.provider,
                )

                for payload in payloads:
                    text_tok = count_text_tokens(payload.text_prompt)
                    img_tok = sum(img_estimator(b) for b in payload.images_b64)

                    est.input_text_tokens += (text_tok + img_tok) * n_samples
                    est.input_image_tokens += img_tok * n_samples
                    est.output_tokens += max_output * n_samples
                    est.num_api_calls += n_samples

                report.add(task_num, est)

        # Print summary
        console.print()
        for task_num, estimates in report.task_reports.items():
            table = Table(
                title=f"Task {task_num} — Estimated Token Usage",
                show_lines=True,
            )
            table.add_column("Model", style="cyan", no_wrap=True)
            table.add_column("Provider", style="dim")
            table.add_column("API Calls", justify="right")
            table.add_column("Input Text", justify="right")
            table.add_column("Input Image", justify="right")
            table.add_column("Input Total", justify="right", style="bold")
            table.add_column(f"Output (max)", justify="right")
            table.add_column("Grand Total", justify="right", style="bold green")

            for est in estimates:
                # Input total = text tokens only (image tokens are already
                # included in the text total to avoid double-counting)
                input_text_only = est.input_text_tokens - est.input_image_tokens
                table.add_row(
                    est.model_name,
                    est.provider,
                    f"{est.num_api_calls:,}",
                    f"{input_text_only:,}",
                    f"{est.input_image_tokens:,}",
                    f"{est.input_text_tokens:,}",
                    f"{est.output_tokens:,}",
                    f"{est.total_tokens:,}",
                )

            console.print(table)
            console.print()

        # Grand totals
        total_calls = sum(
            e.num_api_calls
            for ests in report.task_reports.values()
            for e in ests
        )
        total_input = sum(
            e.input_text_tokens
            for ests in report.task_reports.values()
            for e in ests
        )
        total_output = sum(
            e.output_tokens
            for ests in report.task_reports.values()
            for e in ests
        )
        console.rule("[bold green]Dry Run Summary")
        console.print(f"  Total API calls:    [bold]{total_calls:,}[/bold]")
        console.print(f"  Total input tokens: [bold]{total_input:,}[/bold]")
        console.print(f"  Total output tokens (max): [bold]{total_output:,}[/bold]")
        console.print(
            f"  [dim]Output is worst-case (max_tokens={max_output} per call). "
            f"Actual usage will be lower.[/dim]"
        )

        return report
