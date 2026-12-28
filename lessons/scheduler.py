"""The smallest request lifecycle scheduler."""
from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class Request:
    request_id: int
    prompt: str
    count: int
    state: State = State.WAITING
    text: str = ""
    allocation: object = None
    error: str = ""


class Scheduler:
    def __init__(self, engine, block_pool=None):
        self.engine = engine
        self.block_pool = block_pool
        self._next_id = 0
        self._queue = []

    def submit(self, prompt, count=4):
        request = Request(self._next_id, prompt, count)
        self._next_id += 1
        if self.block_pool is not None:
            # Reserve the prompt and the maximum generated tokens up front.
            token_count = int(self.engine.encode(prompt).shape[1]) + count
            request.allocation = self.block_pool.reserve(request.request_id,
                                                         token_count)
        self._queue.append(request)
        return request

    def cancel(self, request_id):
        for request in self._queue:
            if request.request_id == request_id and request.state == State.WAITING:
                request.state = State.CANCELLED
                self._release(request)
                return True
        return False

    def run(self):
        for request in self._queue:
            if request.state == State.CANCELLED:
                continue
            request.state = State.RUNNING
            try:
                request.text = self.engine.generate(request.prompt, request.count)
                request.state = State.FINISHED
            except Exception as exc:
                request.error = str(exc)
                request.state = State.FAILED
            finally:
                self._release(request)
        return list(self._queue)

    def run_batch(self):
        """Execute all waiting requests in one static cached batch."""
        pending = [request for request in self._queue
                   if request.state == State.WAITING]
        if pending:
            for request in pending:
                request.state = State.RUNNING
            try:
                texts = self.engine.generate_batch_cached(
                    [request.prompt for request in pending],
                    [request.count for request in pending],
                )
                for request, text in zip(pending, texts):
                    request.text = text
                    request.state = State.FINISHED
            except Exception as exc:
                for request in pending:
                    request.error = str(exc)
                    request.state = State.FAILED
            finally:
                for request in pending:
                    self._release(request)
        return list(self._queue)

    def run_continuous(self, max_batch_size=2):
        """Process waiting requests in bounded iteration-level batches."""
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        while True:
            pending = [r for r in self._queue if r.state == State.WAITING]
            if not pending:
                break
            batch = pending[:max_batch_size]
            for request in batch:
                request.state = State.RUNNING
            try:
                generator = getattr(self.engine, "generate_batch_compact", None)
                if generator is None:
                    texts = [self.engine.generate(r.prompt, r.count) for r in batch]
                else:
                    texts = generator([r.prompt for r in batch],
                                      [r.count for r in batch])
                for request, text in zip(batch, texts):
                    request.text = text
                    request.state = State.FINISHED
            except Exception as exc:
                for request in batch:
                    request.error = str(exc)
                    request.state = State.FAILED
            finally:
                for request in batch:
                    self._release(request)
        return list(self._queue)

    def _release(self, request):
        if self.block_pool is not None and request.allocation is not None:
            self.block_pool.release(request.request_id)
            request.allocation = None
