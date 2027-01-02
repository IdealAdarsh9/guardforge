"""A private, throw-away Redis for tests: a real `redis-server` on a unix socket.

No network port is opened, nothing is shared between test runs, and the server can be
stopped and restarted to test outages for real. If the binary is missing the tests that need
it are skipped, unless REQUIRE_REDIS_TESTS=1 (CI sets it) in which case they FAIL, so the
shared-state tests can never silently stop running.
"""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

REDIS_BIN = shutil.which("redis-server")


def require_redis() -> None:
    if REDIS_BIN is None:
        message = "redis-server is not installed"
        if os.getenv("REQUIRE_REDIS_TESTS") == "1":
            pytest.fail(message + " (REQUIRE_REDIS_TESTS=1)")
        pytest.skip(message)


class LocalRedis:
    def __init__(self, extra_args: tuple[str, ...] = ()):
        require_redis()
        self.dir = Path(tempfile.mkdtemp(prefix="gf-redis-"))
        self.socket = self.dir / "redis.sock"
        self.extra = extra_args
        self.proc: subprocess.Popen | None = None
        self.start()

    @property
    def url(self) -> str:
        return f"unix://{self.socket}"

    def start(self) -> None:
        assert self.proc is None
        self.proc = subprocess.Popen(
            [REDIS_BIN, "--port", "0", "--unixsocket", str(self.socket), "--unixsocketperm", "600",
             "--save", "", "--appendonly", "no", "--dir", str(self.dir), *self.extra],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.socket.exists():
                probe = subprocess.run([shutil.which("redis-cli"), "-s", str(self.socket), "ping"],
                                       capture_output=True, text=True)
                if "PONG" in probe.stdout or "NOAUTH" in probe.stdout:
                    return
            time.sleep(0.05)
        raise RuntimeError("redis-server did not start")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait(timeout=10)
            self.proc = None
            try:
                self.socket.unlink()
            except FileNotFoundError:
                pass

    def restart(self) -> None:
        self.stop()
        self.start()

    def cli(self, *args: str) -> str:
        return subprocess.run([shutil.which("redis-cli"), "-s", str(self.socket), *args],
                              capture_output=True, text=True).stdout.strip()

    def close(self) -> None:
        self.stop()
        shutil.rmtree(self.dir, ignore_errors=True)
