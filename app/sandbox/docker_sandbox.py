# app/sandbox/docker_sandbox.py
from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import time
from uuid import UUID

from app.config import settings

logger = logging.getLogger(__name__)

# Restricts container name suffixes to safe Docker-compatible characters
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")
# Keeps sanitized user IDs well within Docker's container name length limit
_MAX_USER_ID_LEN = 64

# Caps container RAM so runaway scripts cannot OOM the host
_MEMORY_LIMIT = "256m"
# Caps container CPU share so one user cannot starve the single uvicorn worker
_CPU_LIMIT = "0.5"
# Caps process count to block fork bombs inside the container
_PIDS_LIMIT = "64"
# Caps writable /workspace tmpfs size to prevent memory-backed disk exhaustion
_WORKSPACE_TMPFS_SIZE = "64m"
# Caps writable /tmp tmpfs size for scratch files and matplotlib cache
_TMP_TMPFS_SIZE = "16m"
# Removes idle user containers after 10 minutes to reclaim host memory
_IDLE_TIMEOUT_S = 600.0
# Bounds docker CLI control commands (inspect/run/rm) so a wedged daemon fails fast
_DOCKER_CMD_TIMEOUT_S = 15.0


def _sanitize_user_id(user_id: UUID | str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(user_id).strip())[:_MAX_USER_ID_LEN]
    if not cleaned:
        raise ValueError("user_id cannot be empty after sanitization")
    return cleaned


def _exec_sync(
    cmd: list[str],
    *,
    stdin_bytes: bytes | None = None,
    timeout: float = _DOCKER_CMD_TIMEOUT_S,
) -> tuple[int, str, bool]:
    try:
        res = subprocess.run(
            cmd,
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        out = (res.stdout or b"").decode("utf-8", errors="replace")
        return res.returncode, out, False
    except subprocess.TimeoutExpired:
        return -1, "", True


async def _run_docker_cli(
    *args: str,
    timeout: float = _DOCKER_CMD_TIMEOUT_S,
) -> tuple[int, str]:
    rc, out, timed_out = await asyncio.to_thread(
        _exec_sync,
        ["docker", *args],
        timeout=timeout,
    )
    if timed_out:
        raise TimeoutError(f"docker {args[0] if args else ''} timed out")
    return rc, out.strip()


class Sandbox:
    """Per-user isolated Docker container backed by the docker CLI."""

    def __init__(self, user_key: str) -> None:
        self.user_key = user_key
        self.container_name = f"hc-{user_key}"
        self.last_used = time.monotonic()
        self._started = False
        self._lock = asyncio.Lock()

    async def ensure_started(self) -> None:
        """Lazily start or adopt the user's running sandbox container."""
        async with self._lock:
            await self._ensure_started_locked()

    async def _ensure_started_locked(self) -> None:
        if self._started:
            return

        rc, out = await _run_docker_cli(
            "inspect", "-f", "{{.State.Running}}", self.container_name
        )

        if rc == 0 and out == "true":
            self._started = True
            self.last_used = time.monotonic()
            logger.debug("Reusing running sandbox container %s", self.container_name)
            return

        if rc == 0:
            await _run_docker_cli("rm", "-f", self.container_name)

        rc, out = await _run_docker_cli(
            "run",
            "-d",
            "--name",
            self.container_name,
            "--network",
            "none",
            "--memory",
            _MEMORY_LIMIT,
            "--cpus",
            _CPU_LIMIT,
            "--pids-limit",
            _PIDS_LIMIT,
            "--read-only",
            "--tmpfs",
            f"/workspace:rw,uid=1000,gid=1000,size={_WORKSPACE_TMPFS_SIZE}",
            "--tmpfs",
            f"/tmp:rw,size={_TMP_TMPFS_SIZE}",
            "--user",
            "1000:1000",
            "-w",
            "/workspace",
            settings.sandbox_image,
            "sleep",
            "infinity",
        )

        if rc != 0:
            raise RuntimeError(
                f"Failed to start sandbox container {self.container_name}: {out}"
            )

        self._started = True
        self.last_used = time.monotonic()
        _sandboxes[self.user_key] = self
        logger.info("Started sandbox container %s", self.container_name)

    async def _kill_running_exec(self) -> None:
        """Kill runaway processes inside the container after a timeout."""
        try:
            # Kills all UID 1000 processes; PID 1 (sleep infinity) ignores SIGKILL in its namespace
            rc, out = await _run_docker_cli(
                "exec",
                self.container_name,
                "/bin/sh",
                "-c",
                "kill -9 -1",
                timeout=5.0,
            )

            if rc not in (0, 137):
                logger.warning(
                    "Cleanup exec failed in %s (rc=%s: %s); removing container",
                    self.container_name,
                    rc,
                    out,
                )
                await self._remove_locked()

        except Exception:
            logger.warning(
                "Error killing timed-out exec in %s; removing container",
                self.container_name,
            )
            await self._remove_locked()

    async def _remove_locked(self) -> None:
        rc, out = await _run_docker_cli("rm", "-f", self.container_name)
        self._started = False

        if rc != 0:
            logger.debug(
                "docker rm -f %s returned %s: %s",
                self.container_name,
                rc,
                out,
            )
        else:
            logger.info("Removed sandbox container %s", self.container_name)

    async def run(self, command: str, stdin: str | None = None) -> str:
        """Execute a shell command in the user's container with SANDBOX_TIMEOUT_S."""
        if not settings.enable_sandbox:
            raise RuntimeError("Docker sandbox is disabled (ENABLE_SANDBOX=false)")

        async with self._lock:
            await self._ensure_started_locked()
            self.last_used = time.monotonic()

            cmd = ["docker", "exec"]

            if stdin is not None:
                cmd.append("-i")

            cmd.extend([self.container_name, "/bin/sh", "-c", command])

            stdin_bytes = stdin.encode("utf-8") if stdin is not None else None

            returncode, output_raw, timed_out = await asyncio.to_thread(
                _exec_sync,
                cmd,
                stdin_bytes=stdin_bytes,
                timeout=settings.sandbox_timeout_s,
            )

            if timed_out:
                await self._kill_running_exec()
                self.last_used = time.monotonic()

                logger.warning(
                    "Sandbox command timed out after %ss in %s",
                    settings.sandbox_timeout_s,
                    self.container_name,
                )

                return "ERROR: timed out"

            self.last_used = time.monotonic()
            output = output_raw.rstrip("\n")

            if output:
                return f"exit_code={returncode}\n{output}"

            return f"exit_code={returncode}"


# In-memory registry of active user sandboxes; safe under a single uvicorn worker
_sandboxes: dict[str, Sandbox] = {}


async def get_sandbox(user_id: UUID | str) -> Sandbox:
    """Return the user's Sandbox, lazily starting its container on first use."""
    if not settings.enable_sandbox:
        raise RuntimeError("Docker sandbox is disabled (ENABLE_SANDBOX=false)")

    user_key = _sanitize_user_id(user_id)
    sandbox = _sandboxes.get(user_key)

    if sandbox is None:
        sandbox = Sandbox(user_key)
        _sandboxes[user_key] = sandbox

    await sandbox.ensure_started()
    return sandbox


async def cleanup_idle() -> int:
    """Remove sandbox containers idle for more than 10 minutes."""
    now = time.monotonic()
    removed = 0

    for user_key, sandbox in list(_sandboxes.items()):
        if sandbox._lock.locked():
            continue

        if now - sandbox.last_used <= _IDLE_TIMEOUT_S:
            continue

        async with sandbox._lock:
            if time.monotonic() - sandbox.last_used <= _IDLE_TIMEOUT_S:
                continue

            await sandbox._remove_locked()
            _sandboxes.pop(user_key, None)
            removed += 1

    return removed