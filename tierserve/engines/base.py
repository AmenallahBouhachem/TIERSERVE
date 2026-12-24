"""Start, watch and stop an inference engine as a child process."""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

RAM_MARGIN = 1_500_000_000  # left free for the system
ENGINE_RAM = 500_000_000  # the engine's own buffers, beside the weights
VRAM_MARGIN = 200 * 2**20  # a full GPU makes the driver swap, which is far slower than leaving a little free


class EngineError(Exception):
    """The engine could not start, crashed, or gave a broken answer."""


def free_ram() -> int:
    return psutil.virtual_memory().available


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ensure_free_ram(needed: int, margin: int = RAM_MARGIN) -> None:
    """Refuse to start a model that would push the PC into swapping."""
    missing = needed + margin - free_ram()
    if missing > 0:
        raise EngineError(
            f"not enough free RAM: needs {needed / 1e9:.1f} GB plus {margin / 1e9:.1f} GB spare, "
            f"{free_ram() / 1e9:.1f} GB is free; close programs using about {missing / 1e9:.1f} GB"
        )


class EngineProcess:
    """Use as a context manager so that the engine always stops."""

    def __init__(self, command, port, log_path, env=None, ready_timeout=300, cwd=None):
        self.command, self.port, self.log_path, self.cwd = command, port, Path(log_path), cwd
        self.env, self.ready_timeout = env or {}, ready_timeout
        self.url = f"http://127.0.0.1:{port}"
        self.load_seconds = None
        self._process = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def exit_code(self) -> int | None:
        return self._process.poll() if self._process else None

    def start(self):
        with socket.socket() as s:
            s.settimeout(0.3)  # Windows needs 2 s to report a closed port; a local server answers at once
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise EngineError(f"port {self.port} is already in use")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # its own process group, so that the stop signal reaches the engine and not us
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
        started = time.perf_counter()
        with open(self.log_path, "wb") as log:
            self._process = subprocess.Popen(
                self.command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, **self.env}, cwd=self.cwd, **options
            )
        try:
            # engines are local and plain HTTP: loading certificates and proxies would only cost time
            with httpx.Client(verify=False, trust_env=False) as http:
                self._wait_until_ready(http, started + self.ready_timeout)
        except BaseException:
            self.stop()
            raise
        self.load_seconds = time.perf_counter() - started
        return self

    def _wait_until_ready(self, http, deadline):
        while time.perf_counter() < deadline:
            if self._process.poll() is not None:
                raise EngineError(f"the engine stopped while starting (exit code {self._process.returncode}):\n{self.log_tail()}")
            try:
                if http.get(self.url + "/health", timeout=httpx.Timeout(5, connect=0.3)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise EngineError(f"the engine was not ready after {self.ready_timeout:g} s:\n{self.log_tail()}")

    def stop(self, patience=20):
        """Ask politely first: llama.cpp writes its cache statistics when it exits normally."""
        if not self.running:
            return
        try:
            children = psutil.Process(self._process.pid).children(recursive=True)
        except psutil.NoSuchProcess:  # it died just now
            children = []
        try:
            self._process.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
            self._process.wait(patience if self.load_seconds is not None else 1)  # still loading: nothing to write
        except (subprocess.TimeoutExpired, OSError):
            self._process.kill()
            self._process.wait(10)
        for child in children:
            if child.is_running():
                child.kill()

    def usage(self) -> dict:
        """Memory held by the engine and the programs it started, and bytes read from disk so far.

        The disk figure is for the whole PC: a model file that is mapped into memory is read by the
        system, and those reads do not show up in the engine's own counters.
        """
        main = psutil.Process(self._process.pid)
        memory = [process.memory_info() for process in [main, *main.children(recursive=True)]]
        private = sum(getattr(m, "private", m.rss) for m in memory)
        return {"rss": sum(m.rss for m in memory), "private": private, "disk_read": psutil.disk_io_counters().read_bytes}

    def log(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def log_tail(self, lines=15) -> str:
        return "\n".join(self.log().splitlines()[-lines:])
