from __future__ import annotations


class CleanupManager:
    """Minimal cleanup manager for Phase 1 interrupt support.

    In later phases this will manage task cancellation, stream
    cleanup, subprocess termination, and log flushing.
    """

    async def cleanup(self) -> None:
        """Run cleanup operations after an agent is interrupted."""
        pass
