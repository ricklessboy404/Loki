"""Stdio MCP bridge for OpenAI Codex CLI (`codex exec` / `codex exec resume`).

Zero external dependencies (Python 3.11+ stdlib only). Supports both
newline-delimited JSON-RPC (MCP stdio standard) and Content-Length framing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


JOBS_ROOT = Path(tempfile.gettempdir()) / "codex_mcp_jobs"
DEFAULT_CODEX_JS = (
    Path.home()
    / "AppData"
    / "Roaming"
    / "npm"
    / "node_modules"
    / "@openai"
    / "codex"
    / "bin"
    / "codex.js"
)


def _find_codex_command() -> list[str]:
    node = shutil.which("node") or r"D:\Node.js\node.exe"
    if Path(node).exists() and DEFAULT_CODEX_JS.exists():
        return [node, str(DEFAULT_CODEX_JS)]
    codex_cmd = shutil.which("codex.cmd") or shutil.which("codex")
    if codex_cmd:
        return [codex_cmd]
    raise FileNotFoundError("Cannot locate @openai/codex CLI executable.")


@dataclass
class CodexJob:
    job_id: str
    mode: str
    cwd: str
    cmd: list[str]
    job_dir: Path
    stdout_path: Path
    stderr_path: Path
    last_msg_path: Path
    proc: subprocess.Popen[bytes]
    started_at: float
    stdout_fp: Any = field(repr=False)
    stderr_fp: Any = field(repr=False)
    stdin_fp: Any = field(repr=False)
    finished_at: float | None = None
    exit_code: int | None = None

    def poll_update(self) -> None:
        if self.exit_code is not None:
            return
        rc = self.proc.poll()
        if rc is not None:
            self.exit_code = rc
            self.finished_at = time.time()
            for fp in (self.stdin_fp, self.stdout_fp, self.stderr_fp):
                try:
                    fp.close()
                except OSError:
                    pass


JOBS: dict[str, CodexJob] = {}
JOBS_LOCK = threading.Lock()


def _extract_session_id(stdout_path: Path) -> str | None:
    if not stdout_path.exists():
        return None
    try:
        text = stdout_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in ("thread_id", "session_id"):
            val = obj.get(key)
            if isinstance(val, str) and val:
                return val
        thread = obj.get("thread")
        if isinstance(thread, dict):
            tid = thread.get("id")
            if isinstance(tid, str) and tid:
                return tid
    return None


def _read_tail(path: Path, max_lines: int) -> str:
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if max_lines <= 0:
        return ""
    return "\n".join(lines[-max_lines:])


def _job_snapshot(job: CodexJob, tail_lines: int = 80) -> dict[str, Any]:
    job.poll_update()
    elapsed = (job.finished_at or time.time()) - job.started_at
    last_message = ""
    if job.last_msg_path.exists():
        try:
            last_message = job.last_msg_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            pass
    return {
        "job_id": job.job_id,
        "status": "running" if job.exit_code is None else "finished",
        "exit_code": job.exit_code,
        "elapsed_s": round(elapsed, 2),
        "cwd": job.cwd,
        "session_id": _extract_session_id(job.stdout_path),
        "last_message": last_message,
        "stdout_tail": _read_tail(job.stdout_path, tail_lines),
        "stderr_tail": _read_tail(job.stderr_path, min(tail_lines, 40)),
        "log_dir": str(job.job_dir),
    }


def _wait_job(job: CodexJob, wait_seconds: int) -> None:
    wait_seconds = max(0, min(int(wait_seconds), 55))
    if wait_seconds == 0:
        job.poll_update()
        return
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        job.poll_update()
        if job.exit_code is not None:
            return
        time.sleep(0.25)
    job.poll_update()


def _launch_codex(
    *,
    mode: str,
    option_args: list[str],
    positional_args: list[str],
    prompt: str,
    cwd: str,
    wait_seconds: int,
) -> dict[str, Any]:
    work_dir = Path(cwd) if cwd else Path.cwd()
    if not work_dir.exists():
        raise FileNotFoundError(f"Working directory does not exist: {work_dir}")

    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    job_id = f"codex-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = job_dir / "prompt.txt"
    stdout_path = job_dir / "stdout.jsonl"
    stderr_path = job_dir / "stderr.log"
    last_msg_path = job_dir / "last_message.txt"

    prompt_path.write_text(prompt, encoding="utf-8")
    base_cmd = _find_codex_command()
    # Place -o <last_msg_path> before positional arguments (SESSION_ID / '-').
    full_cmd = [*base_cmd, *option_args, "-o", str(last_msg_path), *positional_args, "-"]

    stdin_fp = prompt_path.open("rb")
    stdout_fp = stdout_path.open("wb")
    stderr_fp = stderr_path.open("wb")

    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    proc = subprocess.Popen(
        full_cmd,
        cwd=str(work_dir),
        stdin=stdin_fp,
        stdout=stdout_fp,
        stderr=stderr_fp,
        creationflags=creationflags,
    )

    job = CodexJob(
        job_id=job_id,
        mode=mode,
        cwd=str(work_dir),
        cmd=full_cmd,
        job_dir=job_dir,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        last_msg_path=last_msg_path,
        proc=proc,
        started_at=time.time(),
        stdout_fp=stdout_fp,
        stderr_fp=stderr_fp,
        stdin_fp=stdin_fp,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job

    _wait_job(job, wait_seconds)
    return _job_snapshot(job)


def _handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "codex_run":
        prompt = str(arguments["prompt"])
        cwd = str(arguments.get("cwd") or os.getcwd())
        sandbox = str(arguments.get("sandbox") or "workspace-write")
        model = arguments.get("model")
        wait_seconds = int(arguments.get("wait_seconds", 15))
        bypass = bool(arguments.get("bypass_approvals", False))

        option_args = ["exec", "--json", "--skip-git-repo-check", "-C", cwd]
        if bypass:
            option_args.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            option_args.extend(["-s", sandbox])
        if model:
            option_args.extend(["-m", str(model)])

        return _launch_codex(
            mode="exec",
            option_args=option_args,
            positional_args=[],
            prompt=prompt,
            cwd=cwd,
            wait_seconds=wait_seconds,
        )

    if name == "codex_resume":
        session_id = str(arguments["session_id"])
        prompt = str(arguments["prompt"])
        cwd = str(arguments.get("cwd") or os.getcwd())
        model = arguments.get("model")
        wait_seconds = int(arguments.get("wait_seconds", 15))
        bypass = bool(arguments.get("bypass_approvals", False))

        option_args = ["exec", "resume", "--json", "--skip-git-repo-check"]
        if bypass:
            option_args.append("--dangerously-bypass-approvals-and-sandbox")
        if model:
            option_args.extend(["-m", str(model)])

        positional_args: list[str]
        if session_id == "--last":
            option_args.append("--last")
            positional_args = []
        else:
            positional_args = [session_id]

        return _launch_codex(
            mode="resume",
            option_args=option_args,
            positional_args=positional_args,
            prompt=prompt,
            cwd=cwd,
            wait_seconds=wait_seconds,
        )

    if name == "codex_status":
        job_id = str(arguments["job_id"])
        tail_lines = int(arguments.get("tail_lines", 80))
        wait_seconds = int(arguments.get("wait_seconds", 0))
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        _wait_job(job, wait_seconds)
        return _job_snapshot(job, tail_lines=tail_lines)

    if name == "codex_stop":
        job_id = str(arguments["job_id"])
        with JOBS_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        job.poll_update()
        if job.exit_code is None:
            job.proc.terminate()
            try:
                job.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                job.proc.kill()
                job.proc.wait(timeout=5)
            job.poll_update()
        snap = _job_snapshot(job, tail_lines=40)
        snap["stopped"] = True
        return snap

    raise ValueError(f"Unknown tool: {name}")


TOOLS = [
    {
        "name": "codex_run",
        "description": (
            "Start an OpenAI Codex CLI (`codex exec`) task in a target directory. "
            "Waits up to `wait_seconds` (max 55s); if still running, returns `status='running'` "
            "with `job_id` so you can poll with `codex_status` without timing out."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Instruction prompt sent to Codex."},
                "cwd": {"type": "string", "description": "Working directory path."},
                "sandbox": {
                    "type": "string",
                    "enum": ["workspace-write", "read-only", "danger-full-access"],
                    "default": "workspace-write",
                },
                "model": {"type": "string", "description": "Optional model override."},
                "wait_seconds": {
                    "type": "integer",
                    "default": 15,
                    "minimum": 0,
                    "maximum": 55,
                    "description": "Seconds to wait before returning running status.",
                },
                "bypass_approvals": {
                    "type": "boolean",
                    "default": False,
                    "description": "Pass --dangerously-bypass-approvals-and-sandbox if true.",
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "codex_status",
        "description": "Check status, session_id, final message, and log tails of a Codex job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID returned by codex_run/codex_resume."},
                "tail_lines": {"type": "integer", "default": 80, "minimum": 0, "maximum": 500},
                "wait_seconds": {
                    "type": "integer",
                    "default": 0,
                    "minimum": 0,
                    "maximum": 55,
                    "description": "Optional wait time before returning status.",
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "codex_resume",
        "description": "Resume an existing Codex session by `session_id` (or '--last') with a follow-up prompt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Session UUID from prior run, or '--last'."},
                "prompt": {"type": "string", "description": "Follow-up prompt for Codex."},
                "cwd": {"type": "string", "description": "Working directory path."},
                "model": {"type": "string", "description": "Optional model override."},
                "wait_seconds": {"type": "integer", "default": 15, "minimum": 0, "maximum": 55},
                "bypass_approvals": {"type": "boolean", "default": False},
            },
            "required": ["session_id", "prompt"],
        },
    },
    {
        "name": "codex_stop",
        "description": "Terminate a running Codex background job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID to terminate."},
            },
            "required": ["job_id"],
        },
    },
]


class StdioTransport:
    def __init__(self) -> None:
        self.use_content_length: bool | None = None
        self._write_lock = threading.Lock()

    def read_message(self) -> dict[str, Any] | None:
        while True:
            raw_line = sys.stdin.buffer.readline()
            if not raw_line:
                return None
            stripped = raw_line.strip()
            if not stripped:
                continue
            if stripped.lower().startswith(b"content-length:"):
                self.use_content_length = True
                length = int(stripped.split(b":", 1)[1].strip())
                while True:
                    hdr = sys.stdin.buffer.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                payload = sys.stdin.buffer.read(length)
                if not payload:
                    return None
                return json.loads(payload.decode("utf-8"))
            if self.use_content_length is None:
                self.use_content_length = False
            return json.loads(stripped.decode("utf-8"))

    def send_message(self, msg: dict[str, Any]) -> None:
        raw = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        with self._write_lock:
            if self.use_content_length:
                header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
                sys.stdout.buffer.write(header + raw)
            else:
                sys.stdout.buffer.write(raw + b"\n")
            sys.stdout.buffer.flush()


def _process_request(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if req_id is None:
        return None

    try:
        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "codex-mcp-bridge", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            try:
                out = _handle_tool_call(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(out, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def main() -> int:
    transport = StdioTransport()
    while True:
        try:
            req = transport.read_message()
        except Exception as exc:
            sys.stderr.write(f"[codex-mcp-bridge] read error: {exc}\n")
            sys.stderr.flush()
            continue
        if req is None:
            break
        resp = _process_request(req)
        if resp is not None:
            transport.send_message(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
