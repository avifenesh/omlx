# SPDX-License-Identifier: Apache-2.0
"""Route preflight waits out a long post-request cleanup instead of rejecting."""

import asyncio

from omlx.engine import base


class _Scheduler:
    def __init__(self, pending_polls):
        self.pending_polls = pending_polls
        self.raised = False

    def preflight_eviction_request(self, *, num_prompt_tokens, request_id):
        return None if self.pending_polls <= 0 else object()

    def has_pending_route_preflight_cleanup(self):
        self.pending_polls -= 1
        return self.pending_polls > 0

    def preflight_or_raise(self, *, num_prompt_tokens, request_id):
        if self.pending_polls > 0:
            self.raised = True
            raise RuntimeError("rejected while cleanup was still pending")


def test_cleanup_longer_than_four_seconds_does_not_reject(monkeypatch):
    monkeypatch.setattr(base, "_PREFLIGHT_CLEANUP_POLL_INTERVAL_S", 0.05)
    scheduler = _Scheduler(pending_polls=110)  # about 5.5 s of cleanup

    async def evict(_request):
        raise AssertionError("no eviction while cleanup is pending")

    asyncio.run(
        base._run_scheduler_preflight_with_cleanup_retry(
            scheduler, num_prompt_tokens=259840, request_id="r", eviction_callback=evict
        )
    )
    assert not scheduler.raised
