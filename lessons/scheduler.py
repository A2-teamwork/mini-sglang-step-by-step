"""The smallest request lifecycle scheduler."""
from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass
class Request:
    request_id: int
    prompt: str
    count: int
    state: State = State.WAITING
    text: str = ""


class Scheduler:
    def __init__(self, engine):
        self.engine = engine
        self._next_id = 0
        self._queue = []

    def submit(self, prompt, count=4):
        request = Request(self._next_id, prompt, count)
        self._next_id += 1
        self._queue.append(request)
        return request

    def cancel(self, request_id):
        for request in self._queue:
            if request.request_id == request_id and request.state == State.WAITING:
                request.state = State.CANCELLED
                return True
        return False

    def run(self):
        for request in self._queue:
            if request.state == State.CANCELLED:
                continue
            request.state = State.RUNNING
            request.text = self.engine.generate(request.prompt, request.count)
            request.state = State.FINISHED
        return list(self._queue)

    def run_batch(self):
        """Execute all waiting requests in one static cached batch."""
        pending = [request for request in self._queue
                   if request.state == State.WAITING]
        if pending:
            for request in pending:
                request.state = State.RUNNING
            texts = self.engine.generate_batch_cached(
                [request.prompt for request in pending],
                max(request.count for request in pending),
            )
            for request, text in zip(pending, texts):
                request.text = text
                request.state = State.FINISHED
        return list(self._queue)
