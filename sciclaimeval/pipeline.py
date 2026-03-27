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
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from .config import Config
from .data.loader import DataLoader
from .data.pair_builder import PairBuilder
from .data.types import Claim, ClaimPair, SampleResult, TaskPrediction, VLMResponse
from .ensemble.aggregator import EnsembleAggregator
from .evaluation import evaluate_task1, evaluate_task2
from .evidence.context import ContextRouter
from .evidence.figure_diff import FigureDiff
from .evidence.table_parser import TableParser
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


class Pipeline:
    """End-to-end SciClaimEval pipeline.

    1. Load data → 2. Build pairs → 3. Process evidence →
    4. Build prompts → 5. Query VLMs → 6. Aggregate → 7. Write output
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.loader = DataLoader(config)
        self.table_parser = TableParser()
        self.figure_diff = FigureDiff(
            ssim_threshold=config.evidence.diff_ssim_threshold
        )
        self.context_router = ContextRouter()
        self.strategy = PromptStrategy(
            strategy=config.prompting.strategy,
            chain_of_thought=config.prompting.chain_of_thought,
            table_parser=self.table_parser if config.evidence.prefer_structured_tables else None,
            figure_diff=self.figure_diff if config.evidence.compute_figure_diffs else None,
            context_router=self.context_router,
        )
        self.aggregator = EnsembleAggregator(
            method=config.ensemble.method,
            pair_consistency=config.ensemble.pair_consistency,
        )
        self._rate_limiter = AsyncRateLimiter(max_per_minute=18)
        self._vllm_manager = VLLMServerManager()
        self._start_local_servers()
        self.backends: list[VLMBackend] = self._init_backends()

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
            "anthropic": self.config.api_keys.anthropic,
            "google": self.config.api_keys.google,
            "openrouter": self.config.api_keys.openrouter,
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

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), console=console,
        ) as progress:
            task = progress.add_task("Task 1 (independent)", total=total_gens)
            advance = lambda: progress.advance(task)

            batching_backends = [b for b in self.backends if b.supports_batching]
            api_backends = [b for b in self.backends if not b.supports_batching]

            # --- Batching backends: chunk payloads and call query_batch ---
            for backend in batching_backends:
                batch_size = self.config.inference.batch_size
                for i in range(0, len(payloads), batch_size):
                    chunk = payloads[i:i + batch_size]
                    prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                    batch_responses = await backend.query_batch(
                        prompts,
                        temperature=self.config.inference.temperature,
                        max_tokens=self.config.inference.max_tokens,
                        n=n,
                        on_sample_done=advance,
                    )
                    for payload, responses in zip(chunk, batch_responses):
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
                            api_backends, payload, on_sample_done=advance,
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

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), console=console,
        ) as progress:
            task = progress.add_task("Task 1 (joint pair)", total=total_gens)
            advance = lambda: progress.advance(task)

            batching_backends = [b for b in self.backends if b.supports_batching]
            api_backends = [b for b in self.backends if not b.supports_batching]

            # --- Batching backends ---
            for backend in batching_backends:
                batch_size = self.config.inference.batch_size
                for i in range(0, len(payloads), batch_size):
                    chunk = payloads[i:i + batch_size]
                    prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                    batch_responses = await backend.query_batch(
                        prompts,
                        temperature=self.config.inference.temperature,
                        max_tokens=self.config.inference.max_tokens,
                        n=n,
                        on_sample_done=advance,
                    )
                    for payload, responses in zip(chunk, batch_responses):
                        _store(payload, responses)

            # --- API backends ---
            if api_backends:
                sem = asyncio.Semaphore(self.config.inference.max_concurrency)

                async def _process(payload: PromptPayload) -> None:
                    async with sem:
                        responses = await self._query_backends(
                            api_backends, payload, on_sample_done=advance,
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

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), console=console,
        ) as progress:
            task = progress.add_task(
                "Task 1 (decomposition)", total=total_gens
            )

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
                        on_sample_done=lambda: progress.advance(task),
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
                        verify_p_filled, on_sample_done=lambda: progress.advance(task),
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
        payloads = self.strategy.prepare_task2(claims)
        console.print(f"  Claims: {len(claims)}  |  Payloads: {len(payloads)}")

        all_results: dict[str, SampleResult] = {}
        n = self.config.inference.num_samples
        n_backends = len(self.backends)
        total_gens = len(payloads) * n * n_backends

        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(), console=console,
        ) as progress:
            task = progress.add_task("Task 2", total=total_gens)
            advance = lambda: progress.advance(task)

            batching_backends = [b for b in self.backends if b.supports_batching]
            api_backends = [b for b in self.backends if not b.supports_batching]

            # --- Batching backends ---
            for backend in batching_backends:
                batch_size = self.config.inference.batch_size
                for i in range(0, len(payloads), batch_size):
                    chunk = payloads[i:i + batch_size]
                    prompts = [(p.text_prompt, p.images_b64) for p in chunk]
                    batch_responses = await backend.query_batch(
                        prompts,
                        temperature=self.config.inference.temperature,
                        max_tokens=self.config.inference.max_tokens,
                        n=n,
                        on_sample_done=advance,
                    )
                    for payload, responses in zip(chunk, batch_responses):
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
                            api_backends, payload, on_sample_done=advance,
                        )
                        if sample_id not in all_results:
                            all_results[sample_id] = SampleResult(claim_id=sample_id)
                        all_results[sample_id].responses.extend(responses)

                await asyncio.gather(*[_process(p) for p in payloads])

        return self.aggregator.aggregate_task2(all_results), claims, all_results

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    async def _query_all_backends(
        self,
        payload: PromptPayload,
        on_sample_done: Callable[[], None] | None = None,
    ) -> list[VLMResponse]:
        """Query all enabled backends with self-consistency sampling."""
        return await self._query_backends(
            self.backends, payload, on_sample_done=on_sample_done,
        )

    async def _query_backends(
        self,
        backends: list[VLMBackend],
        payload: PromptPayload,
        on_sample_done: Callable[[], None] | None = None,
    ) -> list[VLMResponse]:
        """Query a specific list of backends with self-consistency sampling."""
        n = self.config.inference.num_samples

        async def _query_backend(backend: VLMBackend) -> list[VLMResponse]:
            try:
                return await backend.query(
                    payload.text_prompt,
                    payload.images_b64,
                    temperature=self.config.inference.temperature,
                    max_tokens=self.config.inference.max_tokens,
                    n=n,
                    on_sample_done=on_sample_done,
                )
            except Exception:
                logger.error(
                    "Backend %s failed for payload %s",
                    backend.model_name,
                    payload.claim_ids,
                    exc_info=True,
                )
                return []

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
                entry["responses"].append({
                    "model": resp.model_name,
                    "predicted_label": resp.predicted_label,
                    "confidence": resp.confidence,
                    "reasoning": resp.reasoning,
                    "raw_response": resp.raw_response,
                })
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
                payloads = self.strategy.prepare_task2(claims)
                console.print(
                    f"  Claims: {len(claims)}  |  Payloads: {len(payloads)}"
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
