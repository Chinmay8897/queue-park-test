"""TTL-based workspace disk cleanup for completed job and stream directories."""
import asyncio
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger("queue_parking_studio.cleanup")


def cleanup_expired_workspaces(
    workspace_dir: Path,
    ttl_hours: float,
    active_ids: set[str] | None = None,
    now: float | None = None,
) -> list[str]:
    """Delete completed workspace folders older than ttl_hours while preserving .gitkeep and active IDs."""
    if not workspace_dir.is_dir():
        return []

    current_time = time.time() if now is None else now
    cutoff = current_time - (max(0.0, float(ttl_hours)) * 3600.0)
    protected = set(active_ids or set())
    removed: list[str] = []

    for entry in workspace_dir.iterdir():
        if entry.name == ".gitkeep" or entry.name in protected:
            continue
        if not entry.is_dir():
            continue

        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue

        if mtime < cutoff:
            try:
                shutil.rmtree(entry)
                removed.append(entry.name)
            except OSError as exc:
                logger.warning("Failed to remove expired workspace %s: %s", entry.name, exc)

    if removed:
        logger.info(
            "Workspace TTL cleanup removed %d expired folders: %s",
            len(removed),
            ", ".join(removed),
        )
    return removed


async def workspace_cleanup_loop(
    workspace_dir: Path,
    ttl_hours: float,
    interval_sec: int,
    get_active_ids: Callable[[], set[str]],
) -> None:
    """Periodically prune completed workspace folders older than ttl_hours."""
    while True:
        try:
            cleanup_expired_workspaces(
                workspace_dir=workspace_dir,
                ttl_hours=ttl_hours,
                active_ids=get_active_ids(),
            )
        except Exception as exc:
            logger.warning("Workspace cleanup pass failed: %s", exc)
        await asyncio.sleep(max(10, int(interval_sec)))
