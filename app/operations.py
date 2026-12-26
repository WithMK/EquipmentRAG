"""Bounded local work and cooperative cancellation, isolated by reader grant."""
from contextlib import contextmanager
import re
import threading
import time
from uuid import uuid4


class ApiRequestError(ValueError):
    """A safe client-facing API request error."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = int(status)


def _validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ApiRequestError("Request ID must be 32 lowercase hex characters")
    return value


class PublicationLock:
    """Writers enter this context. Readers acquire only the underlying lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.epoch = 0

    def __enter__(self):
        self.lock.acquire()
        self.epoch += 1
        return self

    def __exit__(self, *_):
        self.lock.release()


class Ticket:
    def __init__(self, timeout):
        self.cancelled = threading.Event()
        self.timeout = timeout

    def check(self):
        if self.cancelled.is_set():
            raise ApiRequestError("Request cancelled", status=409)

    @contextmanager
    def acquire(self, lock):
        deadline = time.monotonic() + self.timeout
        while True:
            self.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ApiRequestError("Queue wait expired", status=429)
            if lock.acquire(timeout=min(remaining, .05)):
                break
        try:
            self.check()
            yield
            self.check()
        finally:
            lock.release()


class WorkPool:
    """Keep search capacity even when the answer provider is stalled."""

    def __init__(self, *, reads=12, answers=3, wait_seconds=30):
        self._limits = {False: threading.BoundedSemaphore(reads), True: threading.BoundedSemaphore(answers)}
        self._guard = threading.Lock()
        self._active = {}
        self._wait = wait_seconds
        self.generation = threading.Lock()

    @contextmanager
    def admit(self, owner, request_id, answering):
        key = (owner, uuid4().hex if request_id is None else _validate_id(request_id))
        slots = self._limits[answering]
        ticket = Ticket(self._wait)
        with self._guard:
            if key in self._active:
                raise ApiRequestError("Request ID already in use", status=409)
            if not slots.acquire(blocking=False):
                raise ApiRequestError("Service busy", status=429)
            self._active[key] = ticket
        try:
            yield ticket
        finally:
            with self._guard:
                del self._active[key]
                slots.release()
        # Linearize cancellation against successful completion.
        ticket.check()

    def cancel(self, owner, request_id):
        with self._guard:
            ticket = self._active.get((owner, _validate_id(request_id)))
            if ticket is None:
                raise ApiRequestError("No matching active request", status=404)
            ticket.cancelled.set()
