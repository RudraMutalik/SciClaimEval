"""SciClaimEval — CLI entry point."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler

from sciclaimeval.config import load_config
from sciclaimeval.pipeline import Pipeline

console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    # Quieten noisy libraries
    for name in ("httpx", "httpcore", "openai", "anthropic", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)


@click.command()
@click.option(
    "-c", "--config",
    default="config.yaml",
    type=click.Path(exists=True),
    help="Path to the YAML configuration file.",
)
@click.option(
    "--task",
    "subtasks",
    type=int,
    multiple=True,
    help="Which subtask(s) to run (1, 2, or both). Overrides config.",
)
@click.option(
    "--split",
    type=click.Choice(["dev", "test"]),
    default=None,
    help="Data split. Overrides config.",
)
@click.option(
    "--strategy",
    type=click.Choice(["independent", "joint_pair", "decomposition"]),
    default=None,
    help="Prompting strategy. Overrides config.",
)
@click.option(
    "--num-samples", "-n",
    type=int,
    default=None,
    help="Self-consistency samples per model. Overrides config.",
)
@click.option(
    "--limit", "-l",
    type=int,
    default=None,
    help="Limit to N claims/samples per task (test run). Overrides config.",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
@click.option(
    "--dry",
    is_flag=True,
    default=False,
    help="Dry run: build payloads and estimate token usage without making API calls.",
)
def main(
    config: str,
    subtasks: tuple[int, ...],
    split: str | None,
    strategy: str | None,
    num_samples: int | None,
    limit: int | None,
    verbose: bool,
    dry: bool,
) -> None:
    """Run the SciClaimEval verification pipeline."""
    _setup_logging(verbose)

    console.rule("[bold cyan]SciClaimEval Pipeline")
    cfg = load_config(config)

    # Apply CLI overrides
    if subtasks:
        cfg.task.subtasks = list(subtasks)
    if split:
        cfg.data.split = split
    if strategy:
        cfg.prompting.strategy = strategy  # type: ignore[assignment]
    if num_samples is not None:
        cfg.inference.num_samples = num_samples
    if limit is not None:
        cfg.data.limit = limit

    console.print(f"  Config:   {config}")
    console.print(f"  Split:    {cfg.data.split}")
    console.print(f"  Tasks:    {cfg.task.subtasks}")
    console.print(f"  Strategy: {cfg.prompting.strategy}")
    console.print(f"  Models:   {[m.name for m in cfg.enabled_models]}")
    console.print(f"  Samples:  {cfg.inference.num_samples}")
    if cfg.data.limit:
        console.print(f"  [yellow]Limit:    {cfg.data.limit} claims/samples per task (test run)[/yellow]")
    if dry:
        console.print(f"  [yellow bold]Mode:     DRY RUN (no API calls)[/yellow bold]")
    console.print()

    pipeline = Pipeline(cfg)

    try:
        if dry:
            asyncio.run(pipeline.dry_run())
        else:
            summary = asyncio.run(pipeline.run())
            console.print()
            console.print("[bold]Summary:[/bold]", summary)
    finally:
        pipeline.shutdown_local_servers()


if __name__ == "__main__":
    main()
