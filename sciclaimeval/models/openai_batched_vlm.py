"""OpenAI Batch API backend — submits JSONL batches and resumes on restart."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from ..data.types import VLMResponse
from .base import VLMBackend
from .batch_state import (
    BatchPayloadEntry,
    BatchRequestCounts,
    BatchState,
    BatchStateManager,
    TERMINAL_STATUSES,
    payload_hash,
)
from .parsing import extract_verdict_logprobs, parse_vlm_response

logger = logging.getLogger(__name__)


# Hardcoded per OpenAI Batch API limits (200 MB file, 50K requests, 24h window).
# Buffer margins protect against minor over-counting at line boundaries.
MAX_BATCH_FILE_BYTES = 180 * 1024 * 1024
MAX_REQUESTS_PER_BATCH = 45_000
POLL_INTERVAL_SECONDS = 15
COMPLETION_WINDOW = "24h"
ENDPOINT = "/v1/chat/completions"


class OpenAIBatchedBackend(VLMBackend):
    """OpenAI Batch API backend (50% cost of synchronous API, ≤24h window).

    Submits one or more JSONL batches via /v1/batches, polls until each
    reaches a terminal status, and persists batch IDs + the custom_id →
    payload_hash mapping under ``state_dir`` so a crashed run can re-attach
    without re-submitting.
    """

    @property
    def supports_logprobs(self) -> bool:
        # Reasoning models reject logprobs *and* non-default temperature.
        return not self._reasoning

    def __init__(
        self,
        model_name: str,
        model_id: str,
        api_key: str,
        *,
        state_dir: Path | str,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        rate_limiter: Any = None,
        reasoning: bool = False,
        retry_failed: bool = True,
        max_requests_per_batch: int = MAX_REQUESTS_PER_BATCH,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, model_id)
        self._client = AsyncOpenAI(api_key=api_key)
        self._reasoning = reasoning
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._rate_limiter = rate_limiter
        # Cap rows per batch; never exceed OpenAI's hard 45K limit. Smaller
        # batches finish faster and limit damage if one stalls or expires.
        self._max_requests_per_batch = max(
            1, min(max_requests_per_batch, MAX_REQUESTS_PER_BATCH)
        )
        # When True, requests that ran but hard-failed are resubmitted on a
        # re-run (alongside requests that never ran). When False, hard-failures
        # are recorded as covered (empty result) and not retried.
        self._retry_failed = retry_failed
        self._state = BatchStateManager(Path(state_dir))
        self._warned_single_query = False

    @property
    def supports_batching(self) -> bool:
        return True

    @property
    def preferred_batch_size(self) -> int:
        # Signal the pipeline to hand all uncached payloads to query_batch()
        # in one call, so we can pack as many requests as possible per batch.
        return sys.maxsize

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    async def query(
        self,
        text_prompt: str,
        images: list[str],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Callable[[], None] | None = None,
        request_logprobs: bool = False,
    ) -> list[VLMResponse]:
        if not self._warned_single_query:
            logger.warning(
                "%s: query() submits a 1-row batch; for decomposition's parse "
                "step, keep a synchronous backend first in your models list.",
                self.model_name,
            )
            self._warned_single_query = True
        out = await self.query_batch(
            [(text_prompt, images)],
            temperature=temperature, max_tokens=max_tokens, n=n,
            on_sample_done=on_sample_done,
            request_logprobs=request_logprobs,
        )
        return out[0] if out else []

    @staticmethod
    def _route_hashes(
        hashes: list[str],
        all_states: list[BatchState],
    ) -> tuple[dict[str, tuple[str, str]], list[str]]:
        """Map each payload_hash to a usable ``(batch_id, custom_id)`` and
        return the de-duplicated list of hashes still uncovered.

        A *terminal* batch entry is usable only if it produced a response
        record — i.e. its ``custom_id`` is a key in ``state.responses`` (a
        request that ran, whether it succeeded or hard-failed).  Entries that
        are absent from a terminal batch's ``responses`` never ran (the batch
        expired or was cancelled before reaching them), so they are left
        uncovered and the caller resubmits them.  Entries of an *in-flight*
        (non-terminal) batch are usable too — the caller will wait on them.

        Sampling settings are encoded in the hash, so any match is safe to
        reuse.  Resolved entries (response present) are preferred over pending
        ones when the same hash appears in more than one batch.
        """
        hash_to_entry: dict[str, tuple[str, str]] = {}
        resolved: set[str] = set()
        for state in all_states:
            terminal = state.status in TERMINAL_STATUSES
            for entry in state.payloads:
                keyed = entry.custom_id in state.responses
                if terminal and not keyed:
                    # Expired / never-ran request: leave it uncovered so the
                    # caller resubmits just this one, not the whole batch.
                    continue
                if entry.payload_hash in resolved:
                    continue  # already have a resolved entry; nothing better
                if keyed or entry.payload_hash not in hash_to_entry:
                    hash_to_entry[entry.payload_hash] = (
                        state.batch_id, entry.custom_id,
                    )
                    if keyed:
                        resolved.add(entry.payload_hash)

        seen: set[str] = set()
        uncovered: list[str] = []
        for h in hashes:
            if h in hash_to_entry or h in seen:
                continue
            seen.add(h)
            uncovered.append(h)
        return hash_to_entry, uncovered

    async def query_batch(
        self,
        prompts: list[tuple[str, list[str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Callable[[], None] | None = None,
        request_logprobs: bool = False,
    ) -> list[list[VLMResponse]]:
        if not prompts:
            return []

        # Reasoning models reject logprobs; disable silently for them.
        effective_request_logprobs = request_logprobs and not self._reasoning

        hashes = [
            payload_hash(
                text, imgs,
                n=n, temperature=temperature, max_tokens=max_tokens,
                reasoning=self._reasoning,
                request_logprobs=effective_request_logprobs,
            )
            for text, imgs in prompts
        ]
        prompt_by_hash: dict[str, tuple[str, list[str]]] = {
            h: (text, imgs) for h, (text, imgs) in zip(hashes, prompts)
        }

        # Clamped progress: each prompt contributes exactly ``n`` sample-events.
        # Multiple submit→wait rounds (e.g. resuming after a batch expired and
        # resubmitting the unfinished remainder) must never fire more than the
        # total, so wrap the callback in a global clamp.
        total_events = len(hashes) * n
        fired = 0

        def fire_one() -> None:
            nonlocal fired
            if on_sample_done is not None and fired < total_events:
                on_sample_done()
                fired += 1

        progress: Callable[[], None] | None = (
            fire_one if on_sample_done is not None else None
        )

        attempted: set[str] = set()       # hashes we've resubmitted this call

        # Fire "already done" progress once, up front, for prompts a *prior*
        # run already resolved (response present on disk). Prompts resolved by
        # this call's own waits are reported by _wait_for_batch instead, so
        # firing here would double-count (the clamp would then peg the bar at
        # 100% before later rounds run).
        if progress is not None:
            init_entry, _ = self._route_hashes(hashes, self._state.list_all())
            for h in hashes:
                entry = init_entry.get(h)
                if entry is None:
                    continue
                bid, cid = entry
                st = self._state.load(bid)
                if st is not None and cid in st.responses:
                    for _ in range(n):
                        progress()

        # Round loop: harvest existing results, resubmit the uncovered (expired
        # / never-ran) remainder, wait, then re-evaluate.  Each uncovered hash
        # is submitted at most once per call, which bounds the loop.
        while True:
            all_states = self._state.list_all()
            states_by_id: dict[str, BatchState] = {
                s.batch_id: s for s in all_states
            }
            hash_to_entry, uncovered = self._route_hashes(hashes, all_states)

            # Submit batches for not-yet-attempted uncovered prompts.
            to_submit = [h for h in uncovered if h not in attempted]
            if to_submit:
                logger.info(
                    "%s: submitting %d new request(s) across OpenAI batches",
                    self.model_name, len(to_submit),
                )
                pack_input = [
                    (i, h, prompt_by_hash[h][0], prompt_by_hash[h][1])
                    for i, h in enumerate(to_submit)
                ]
                chunks = self._pack_chunks(
                    pack_input, n=n, temperature=temperature,
                    max_tokens=max_tokens,
                    request_logprobs=effective_request_logprobs,
                )
                for chunk in chunks:
                    await self._submit_chunk(
                        chunk, n=n, temperature=temperature, max_tokens=max_tokens,
                    )
                attempted.update(to_submit)
                # Re-read state so the freshly submitted batches are routed.
                all_states = self._state.list_all()
                states_by_id = {s.batch_id: s for s in all_states}
                hash_to_entry, _ = self._route_hashes(hashes, all_states)

            # Batches we still need to wait on: those holding an unresolved
            # entry for one of our prompts that is not yet terminal.
            batch_wait_count: dict[str, int] = {}
            for h in hashes:
                entry = hash_to_entry.get(h)
                if entry is None:
                    continue
                bid, cid = entry
                st = states_by_id.get(bid)
                if st is None or st.status in TERMINAL_STATUSES:
                    continue
                if cid in st.responses:
                    continue
                batch_wait_count[bid] = batch_wait_count.get(bid, 0) + 1

            if not batch_wait_count:
                # Nothing left in flight and nothing new to submit → done.
                break

            await asyncio.gather(*[
                self._wait_for_batch(
                    bid,
                    our_request_count=count,
                    n=n,
                    on_sample_done=progress,
                )
                for bid, count in batch_wait_count.items()
            ])

        # Top up any unfired progress so the bar reaches 100%.
        if progress is not None:
            while fired < total_events:
                progress()

        # Assemble final results in original input order.
        final_states = self._state.list_all()
        hash_to_entry, _ = self._route_hashes(hashes, final_states)
        out: list[list[VLMResponse]] = []
        for h in hashes:
            entry = hash_to_entry.get(h)
            if entry is None:
                out.append([])
                continue
            bid, custom_id = entry
            st = self._state.load(bid)
            if st is None:
                out.append([])
                continue
            resp_dicts = st.responses.get(custom_id, [])
            out.append([VLMResponse(**d) for d in resp_dicts])
        return out

    # ------------------------------------------------------------------
    # Request building & chunk packing
    # ------------------------------------------------------------------

    def _build_request_body(
        self,
        text: str,
        images: list[str],
        *,
        temperature: float,
        max_tokens: int,
        n: int,
        request_logprobs: bool = False,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{img}",
                    "detail": "high",
                },
            }
            for img in images
        ]
        content.append({"type": "text", "text": text})
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "max_completion_tokens": max_tokens,
            "n": n,
        }
        if not self._reasoning:
            body["temperature"] = temperature
        if request_logprobs and not self._reasoning:
            body["logprobs"] = True
            body["top_logprobs"] = 5
        return body

    def _pack_chunks(
        self,
        uncovered: list[tuple[int, str, str, list[str]]],
        *,
        n: int,
        temperature: float,
        max_tokens: int,
        request_logprobs: bool = False,
    ) -> list[list[tuple[str, dict[str, Any]]]]:
        """Greedily pack prompts into chunks under file-size & request-count caps."""
        chunks: list[list[tuple[str, dict[str, Any]]]] = []
        current: list[tuple[str, dict[str, Any]]] = []
        current_bytes = 0

        for _orig_idx, h, text, imgs in uncovered:
            body = self._build_request_body(
                text, imgs,
                temperature=temperature, max_tokens=max_tokens, n=n,
                request_logprobs=request_logprobs,
            )
            line_bytes = len(json.dumps({
                "custom_id": "p_00000",
                "method": "POST",
                "url": ENDPOINT,
                "body": body,
            }, ensure_ascii=False).encode("utf-8")) + 1

            if current and (
                current_bytes + line_bytes > MAX_BATCH_FILE_BYTES
                or len(current) >= self._max_requests_per_batch
            ):
                chunks.append(current)
                current = []
                current_bytes = 0

            current.append((h, body))
            current_bytes += line_bytes

        if current:
            chunks.append(current)
        return chunks

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    async def _submit_chunk(
        self,
        chunk: list[tuple[str, dict[str, Any]]],
        *,
        n: int,
        temperature: float,
        max_tokens: int,
    ) -> BatchState:
        """Upload JSONL → create batch → persist state file (before any further awaits)."""
        lines: list[str] = []
        payload_entries: list[BatchPayloadEntry] = []
        for i, (h, body) in enumerate(chunk):
            custom_id = f"p_{i:05d}"
            lines.append(json.dumps({
                "custom_id": custom_id,
                "method": "POST",
                "url": ENDPOINT,
                "body": body,
            }, ensure_ascii=False))
            payload_entries.append(BatchPayloadEntry(custom_id=custom_id, payload_hash=h))

        jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        file_obj = await self._with_retry(
            "files.create",
            lambda: self._client.files.create(
                file=("batch.jsonl", jsonl_bytes),
                purpose="batch",
            ),
        )
        batch = await self._with_retry(
            "batches.create",
            lambda: self._client.batches.create(
                input_file_id=file_obj.id,
                endpoint=ENDPOINT,
                completion_window=COMPLETION_WINDOW,
            ),
        )

        rc = getattr(batch, "request_counts", None)
        state = BatchState(
            batch_id=batch.id,
            openai_input_file_id=file_obj.id,
            status=batch.status,
            submitted_at=time.time(),
            model_name=self.model_name,
            model_id=self.model_id,
            reasoning=self._reasoning,
            n_samples=n,
            temperature=temperature,
            max_tokens=max_tokens,
            request_counts=BatchRequestCounts(
                total=getattr(rc, "total", 0) or 0,
                completed=getattr(rc, "completed", 0) or 0,
                failed=getattr(rc, "failed", 0) or 0,
            ),
            payloads=payload_entries,
        )
        self._state.write(state)
        logger.info(
            "%s: submitted batch %s (%d requests, input_file=%s)",
            self.model_name, batch.id, len(payload_entries), file_obj.id,
        )
        return state

    # ------------------------------------------------------------------
    # Polling & completion
    # ------------------------------------------------------------------

    async def _wait_for_batch(
        self,
        batch_id: str,
        *,
        our_request_count: int,
        n: int,
        on_sample_done: Callable[[], None] | None,
    ) -> None:
        """Poll until terminal; fire `on_sample_done` proportionally to OUR share.

        `our_request_count` is how many requests in this batch belong to the
        current `query_batch` call.  Each request asks for `n` samples, so our
        total progress contribution is `our_request_count * n` events.  We
        scale by `completed/total` for batches that contain other requests
        (resumed runs with a subset of prior payloads).
        """
        our_total_samples = our_request_count * n
        our_fired = 0
        terminal_status: str | None = None

        while True:
            try:
                batch_obj = await self._client.batches.retrieve(batch_id)
            except Exception:
                logger.warning(
                    "%s: failed to retrieve batch %s, retrying in %ds",
                    self.model_name, batch_id, POLL_INTERVAL_SECONDS,
                    exc_info=True,
                )
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            rc = getattr(batch_obj, "request_counts", None)
            total_req = (getattr(rc, "total", 0) if rc else 0) or 0
            done_req = (getattr(rc, "completed", 0) if rc else 0) or 0
            failed_req = (getattr(rc, "failed", 0) if rc else 0) or 0

            state = self._state.load(batch_id)
            if state is not None:
                state.status = batch_obj.status
                state.request_counts = BatchRequestCounts(
                    total=total_req, completed=done_req, failed=failed_req,
                )
                self._state.write(state)

            if on_sample_done and our_total_samples > 0:
                denom = total_req or (len(state.payloads) if state else 0)
                if denom > 0:
                    target = min(
                        our_total_samples,
                        (done_req * our_total_samples) // denom,
                    )
                    while our_fired < target:
                        on_sample_done()
                        our_fired += 1

            if batch_obj.status in TERMINAL_STATUSES:
                terminal_status = batch_obj.status
                break

            await asyncio.sleep(POLL_INTERVAL_SECONDS)

        output_file_id = getattr(batch_obj, "output_file_id", None)
        error_file_id = getattr(batch_obj, "error_file_id", None)
        rc = getattr(batch_obj, "request_counts", None)
        total = (getattr(rc, "total", 0) if rc else 0) or 0
        completed = (getattr(rc, "completed", 0) if rc else 0) or 0
        failed = (getattr(rc, "failed", 0) if rc else 0) or 0

        if terminal_status != "completed":
            # An expired batch still exposes whatever requests finished before
            # the 24h window closed (and a cancelled one whatever ran before
            # cancellation). Harvest those instead of discarding them; the
            # unfinished remainder is absent from the output file, so it stays
            # uncovered and gets resubmitted on the next round / run.
            logger.warning(
                "%s: batch %s ended with status=%s (completed=%d, failed=%d, total=%d)",
                self.model_name, batch_id, terminal_status, completed, failed, total,
            )

        if output_file_id:
            await self._download_and_parse(batch_id, output_file_id, error_file_id)
            unfinished = total - completed - failed if total else 0
            if failed > 0 or unfinished > 0:
                logger.warning(
                    "%s: batch %s — %d completed, %d failed, %d unfinished of %d; "
                    "failed/unfinished requests will be resubmitted",
                    self.model_name, batch_id, completed, failed,
                    max(0, unfinished), total,
                )
                await self._log_error_file_sample(batch_id, error_file_id)
        else:
            # No output file at all: either every request failed (OpenAI emits
            # only an error file) or the batch expired before anything ran.
            # Surface the first few errors so the user can see what's broken
            # (invalid model id, bad image, unsupported param, etc.).
            logger.warning(
                "%s: batch %s status=%s with no output_file_id "
                "(completed=%d, failed=%d/%d, error_file_id=%s)",
                self.model_name, batch_id, terminal_status,
                completed, failed, total, error_file_id,
            )
            await self._log_error_file_sample(batch_id, error_file_id)

        # Top up progress for the requests that produced a result (completed
        # or hard-failed). A batch that completed normally fires its full
        # share; an expired batch fires only the finished fraction, leaving the
        # unfinished remainder for the resubmission round so the bar doesn't
        # jump to 100% before that work actually runs. Any residual deficit is
        # squared away by query_batch's final top-up once all rounds finish.
        if on_sample_done and our_total_samples > 0:
            resolved_req = completed + failed
            if total > 0:
                target = min(
                    our_total_samples,
                    (resolved_req * our_total_samples) // total,
                )
            else:
                target = our_total_samples
            while our_fired < target:
                on_sample_done()
                our_fired += 1

    async def _download_and_parse(
        self,
        batch_id: str,
        output_file_id: str,
        error_file_id: str | None,
    ) -> None:
        """Download batch output JSONL, parse each response, persist to state file."""
        state = self._state.load(batch_id)
        if state is None:
            logger.error(
                "%s: no state file for batch %s — cannot persist results",
                self.model_name, batch_id,
            )
            return

        try:
            content = await self._with_retry(
                "files.content",
                lambda: self._client.files.content(output_file_id),
            )
            text = self._response_text(content)
        except Exception:
            logger.error(
                "%s: failed to download output file %s for batch %s",
                self.model_name, output_file_id, batch_id, exc_info=True,
            )
            return

        responses: dict[str, list[dict[str, Any]]] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("%s: malformed line in batch output", self.model_name)
                continue
            cid = obj.get("custom_id")
            if not cid:
                continue
            error = obj.get("error")
            response_obj = obj.get("response") or {}
            body = response_obj.get("body") or {}
            choices = body.get("choices") or []
            if error or not choices:
                responses[cid] = []
                continue
            vlm_list: list[dict[str, Any]] = []
            for choice in choices:
                msg = (choice or {}).get("message") or {}
                raw = msg.get("content") or ""
                label, confidence, reasoning = parse_vlm_response(raw)
                # Logprobs are present iff request_logprobs was set at submission.
                lp_obj = (choice or {}).get("logprobs") or {}
                lp_content = lp_obj.get("content") if isinstance(lp_obj, dict) else None
                token_logprobs = extract_verdict_logprobs(lp_content)
                vlm_list.append({
                    "model_name": self.model_name,
                    "predicted_label": label,
                    "confidence": confidence,
                    "reasoning": reasoning,
                    "raw_response": raw,
                    "token_logprobs": token_logprobs,
                })
            responses[cid] = vlm_list

        # When NOT retrying failures, record requests that ran but hard-failed
        # (present in the error file) as empty results so a resume treats them
        # as covered and does not resubmit them. When retry_failed is True
        # (the default) we skip this, leaving hard-failures unkeyed — just like
        # requests that never ran — so they are resubmitted on the re-run.
        if not self._retry_failed:
            for cid in await self._failed_custom_ids(batch_id, error_file_id):
                responses.setdefault(cid, [])

        state.openai_output_file_id = output_file_id
        state.openai_error_file_id = error_file_id
        state.completed_at = time.time()
        state.responses = responses
        self._state.write(state)
        logger.info(
            "%s: batch %s parsed (%d/%d responses populated)",
            self.model_name, batch_id, len(responses), len(state.payloads),
        )

    async def _failed_custom_ids(
        self, batch_id: str, error_file_id: str | None,
    ) -> set[str]:
        """Return the set of custom_ids that ran but errored, from the error file.

        Used to mark hard-failed requests as covered (empty result) so a resume
        doesn't resubmit them indefinitely. Returns an empty set when there is
        no error file or it can't be read — callers degrade gracefully.
        """
        if not error_file_id:
            return set()
        try:
            content = await self._with_retry(
                "files.content(errors)",
                lambda: self._client.files.content(error_file_id),
            )
            text = self._response_text(content)
        except Exception:
            logger.error(
                "%s: failed to download error file %s for batch %s",
                self.model_name, error_file_id, batch_id, exc_info=True,
            )
            return set()
        cids: set[str] = set()
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = obj.get("custom_id")
            if cid:
                cids.add(cid)
        return cids

    async def _log_error_file_sample(
        self,
        batch_id: str,
        error_file_id: str | None,
        max_examples: int = 3,
    ) -> None:
        """Download the batch error file and log a few example errors.

        OpenAI writes per-request errors into a separate JSONL file when a
        batch has failures.  When every request fails, there's no output file
        at all — just this one.  Surfacing the first few errors tells the
        user exactly what's wrong (model id, image, unsupported param, etc.).
        """
        if not error_file_id:
            logger.warning(
                "%s: batch %s has no error_file_id either — nothing to inspect",
                self.model_name, batch_id,
            )
            return
        try:
            content = await self._with_retry(
                "files.content(errors)",
                lambda: self._client.files.content(error_file_id),
            )
            text = self._response_text(content)
        except Exception:
            logger.error(
                "%s: failed to download error file %s for batch %s",
                self.model_name, error_file_id, batch_id, exc_info=True,
            )
            return

        n_seen = 0
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = obj.get("custom_id", "?")
            # Per-request error sits either at the top level (`error`) or
            # inside `response.body.error` depending on what failed.
            err = obj.get("error")
            if err is None:
                resp = obj.get("response") or {}
                body = resp.get("body") or {}
                err = body.get("error")
            if err is None:
                continue
            if isinstance(err, dict):
                code = err.get("code") or err.get("type") or "?"
                msg = (err.get("message") or "").strip()
            else:
                code = "?"
                msg = str(err)
            logger.warning(
                "%s:   error[%s] code=%s msg=%s",
                self.model_name, cid, code, msg[:300],
            )
            n_seen += 1
            if n_seen >= max_examples:
                break
        if n_seen == 0:
            logger.warning(
                "%s: error file %s for batch %s parsed but contained no error records",
                self.model_name, error_file_id, batch_id,
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _with_retry(self, op_name: str, fn: Callable[[], Any]) -> Any:
        """Retry a transient OpenAI API call with exponential backoff."""
        last_exc: Exception | None = None
        for attempt in range(max(1, self._max_retries)):
            try:
                return await fn()
            except Exception as e:
                last_exc = e
                if attempt == self._max_retries - 1:
                    break
                wait = min(60.0, (2 ** attempt) * self._retry_base_delay)
                logger.warning(
                    "%s: %s attempt %d/%d failed (%s); retrying in %.1fs",
                    self.model_name, op_name, attempt + 1, self._max_retries, e, wait,
                )
                await asyncio.sleep(wait)
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _response_text(content: Any) -> str:
        """Extract decoded text from an openai SDK file-content response."""
        if hasattr(content, "text"):
            t = content.text
            if isinstance(t, str):
                return t
        if hasattr(content, "content"):
            c = content.content
            if isinstance(c, (bytes, bytearray)):
                return bytes(c).decode("utf-8", errors="replace")
            if isinstance(c, str):
                return c
        if hasattr(content, "read"):
            r = content.read()
            if isinstance(r, (bytes, bytearray)):
                return bytes(r).decode("utf-8", errors="replace")
            if isinstance(r, str):
                return r
        return str(content)
