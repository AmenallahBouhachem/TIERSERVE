"""Keeps one engine running: starts it, notices when it dies, and starts it again."""

import threading
import time

from tierserve.engines.base import EngineError


class Supervisor:
    """Use as a context manager. `make` returns a new, not yet started engine process."""

    def __init__(self, make, delays=(1, 5, 30), stable=60, say=lambda text: None):
        self._make, self._delays, self._stable, self._say = make, delays, stable, say
        self._leaving = threading.Event()
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self.process = None
        self.restarts = 0
        self.gave_up = False

    def __enter__(self):
        self.process = self._make().start()  # a model that never loaded will not load the second time either
        self._watcher.start()
        return self

    def __exit__(self, *_):
        self._leaving.set()
        while self._watcher.is_alive():  # it may be in the middle of a restart
            self.process.stop()
            self._watcher.join(0.2)
        self.process.stop()

    @property
    def ready(self) -> bool:
        return self.process.load_seconds is not None and self.process.running

    @property
    def url(self) -> str:
        return self.process.url

    def _watch(self):
        failures, started = 0, time.monotonic()
        while not self._leaving.wait(0.1):
            if self.process.running:
                continue
            if time.monotonic() - started > self._stable:
                failures = 0
            if failures == len(self._delays):
                self.gave_up = True
                return self._say(f"the engine stopped {failures + 1} times in a row: giving up")
            self._say(f"the engine stopped (exit code {self.process.exit_code}), starting it again in {self._delays[failures]:g} s")
            if self._leaving.wait(self._delays[failures]):
                return
            failures += 1
            self.restarts += 1
            started = time.monotonic()
            try:
                self.process = self._make()
                self.process.start()
                self._say(f"the engine is back after {self.process.load_seconds:.0f} s")
            except EngineError as e:
                if not self._leaving.is_set():
                    self._say(str(e))
