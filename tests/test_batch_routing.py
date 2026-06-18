"""Unit tests for OpenAIBatchedBackend._route_hashes (resume routing logic).

These exercise the pure routing decision — which prompts are already covered by
an existing batch vs. which must be resubmitted — without any network calls or
batch creation. The scenario mirrors a batch that hit the 24h window: some
requests completed, some hard-failed, and the remainder never ran.
"""

from __future__ import annotations

from sciclaimeval.models.batch_state import BatchPayloadEntry, BatchState
from sciclaimeval.models.openai_batched_vlm import OpenAIBatchedBackend


def _state(
    batch_id: str,
    status: str,
    hash_by_cid: dict[str, str],
    responses: dict[str, list] | None = None,
) -> BatchState:
    return BatchState(
        batch_id=batch_id,
        openai_input_file_id=f"file-{batch_id}",
        status=status,
        submitted_at=0.0,
        model_name="m",
        model_id="m",
        payloads=[
            BatchPayloadEntry(custom_id=cid, payload_hash=h)
            for cid, h in hash_by_cid.items()
        ],
        responses=responses or {},
    )


def test_inflight_batch_covers_everything() -> None:
    """A non-terminal batch covers all its hashes (caller waits, no resubmit)."""
    hashes = ["h0", "h1", "h2"]
    st = _state("b1", "finalizing", {"p0": "h0", "p1": "h1", "p2": "h2"})
    entry, uncovered = OpenAIBatchedBackend._route_hashes(hashes, [st])
    assert uncovered == []
    assert entry["h0"] == ("b1", "p0")


def test_expired_batch_resubmits_only_unfinished() -> None:
    """Expired batch: completed + hard-failed covered; never-ran resubmitted."""
    hashes = ["h0", "h1", "h2", "h3", "h4"]
    st = _state(
        "b1",
        "expired",
        {"p0": "h0", "p1": "h1", "p2": "h2", "p3": "h3", "p4": "h4"},
        responses={
            "p0": [{"x": 1}],  # completed
            "p1": [{"x": 1}],  # completed
            "p2": [],          # ran but hard-failed (in error file)
            # p3, p4 absent -> never ran (batch expired before reaching them)
        },
    )
    entry, uncovered = OpenAIBatchedBackend._route_hashes(hashes, [st])
    assert uncovered == ["h3", "h4"]
    assert entry["h0"] == ("b1", "p0")
    assert entry["h2"] == ("b1", "p2")  # failed-but-covered, not resubmitted
    assert "h3" not in entry
    assert "h4" not in entry


def test_resolved_entry_preferred_over_pending() -> None:
    """When a hash lives in two batches, the one with a response record wins."""
    hashes = ["h0", "h3"]
    expired = _state(
        "b1", "expired",
        {"p0": "h0", "p3": "h3"},
        responses={"p0": [{"x": 1}]},  # h0 resolved here; h3 never ran
    )
    inflight = _state(
        "b2", "in_progress",
        {"q0": "h0", "q3": "h3"},      # both pending here
    )
    entry, uncovered = OpenAIBatchedBackend._route_hashes(hashes, [expired, inflight])
    assert entry["h0"] == ("b1", "p0")   # resolved beats pending
    assert entry["h3"] == ("b2", "q3")   # only the in-flight batch has it usable
    assert uncovered == []


def test_failed_only_batch_leaves_nothing_to_resubmit_for_failures() -> None:
    """Hard-failed requests stay covered across runs (no infinite resubmission)."""
    hashes = ["h0"]
    st = _state("b1", "completed", {"p0": "h0"}, responses={"p0": []})
    entry, uncovered = OpenAIBatchedBackend._route_hashes(hashes, [st])
    assert uncovered == []
    assert entry["h0"] == ("b1", "p0")


def test_dedup_uncovered_preserves_order() -> None:
    hashes = ["h0", "h1", "h0", "h2", "h1"]
    entry, uncovered = OpenAIBatchedBackend._route_hashes(hashes, [])
    assert uncovered == ["h0", "h1", "h2"]
    assert entry == {}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
