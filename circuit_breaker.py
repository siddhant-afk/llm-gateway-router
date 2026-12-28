import asyncio
from time import monotonic

class CircuitOpenError(Exception):
    pass

class CircuitBreaker:
    def __init__(self, failure_threshold : int = 3,
                 reset_timeout: int = 15):

        if failure_threshold <= 0 or reset_timeout <= 0:
            raise ValueError("Threshold and reset timeout must be positive.")

        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout

        self.state = "closed"
        self.failure_count = 0
        self.opened_at : float | None = None
        self.probe_in_flight = False
        self.lock = asyncio.Lock()

    async def before_call(self) -> None:
        async with self.lock:
            if self.state == "open":
                elapsed = monotonic() - self.opened_at

                if elapsed < self.reset_timeout:
                    raise CircuitOpenError("Circuit is open.")

                self.state = "half-open"

            if self.state == "half-open":
                if self.probe_in_flight:
                    raise CircuitOpenError("Recovery probe is already running.")

                self.probe_in_flight = True

    async def record_success(self) -> None:
        async with self.lock:
            self.state = "closed"
            self.failure_count = 0
            self.opened_at = None
            self.probe_in_flight = False

    
    async def record_failure(self) -> None:
        async with self.lock:
            self.failure_count += 1
            self.probe_in_flight = False

            if (
                self.state == "half-open"
                or self.failure_count >= self.failure_threshold
            ):
                self.state = "open"
                self.opened_at = monotonic()

    def release_probe(self) -> None:
        """End a call that showed neither success nor failure."""
        self.probe_in_flight = False
