"""Local web chat UI for the built-in assistant (``synth ui``). Standard library only.

Threads and loops:

- One asyncio loop runs in a background thread and owns one :class:`Agent`
  (one chat session per server; "new chat" restarts it with a fresh session).
- HTTP handler threads (``ThreadingHTTPServer``) hand work to that loop with
  ``asyncio.run_coroutine_threadsafe``. Only one user message is in flight at
  a time; a second one gets 409.
- Agent events are appended to a list with sequence numbers.
  ``GET /api/events?after=N`` long-polls until there is something newer.
- When the model calls ``start_generation`` the agent's ``confirm`` callback
  parks a future; ``POST /api/approve`` resolves it.

Security (a local app that can start hour-long jobs):

- binds 127.0.0.1 by default;
- a random token is generated at startup and put in the URL that is printed
  and opened; every API call must send it in the ``X-Synth-Token`` header
  (image URLs may carry it as ``?token=`` since ``<img>`` can't set headers);
- the Host header must name this server (DNS-rebinding guard);
- no CORS headers, a strict CSP, ``Referrer-Policy: no-referrer``;
- ``/images/<name>`` only serves files directly inside the agent's image dir.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import mimetypes
import re
import secrets
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from ..workspace import Workspace
from .loop import Agent
from .types import Provider

STATIC = Path(__file__).parent / "static"
TOKEN_HEADER = "X-Synth-Token"
POLL_TIMEOUT = 25.0
MAX_BODY = 1 << 20
IMAGE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.(png|jpe?g|webp|gif)$")

CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class ChatServer(ThreadingHTTPServer):
    """HTTP server + agent loop. Create with :func:`make_app`, run ``serve_forever()``,
    stop with ``close()``."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, provider: Provider, workspace: Workspace, host: str = "127.0.0.1",
                 port: int = 0, token: str | None = None):
        super().__init__((host, port), _Handler)
        self.provider = provider
        self.ws = workspace
        self.token = token or secrets.token_urlsafe(24)
        self.port = self.server_address[1]
        self.allowed_hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}",
                              f"[::1]:{self.port}", f"{host}:{self.port}"}
        self.url = f"http://{'127.0.0.1' if host in ('', '0.0.0.0') else host}:{self.port}/?token={self.token}"

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._events: list[dict] = []
        self._seq = 0
        self.busy = False
        self.usage: dict[str, int] = {}
        self._pending: tuple[dict, asyncio.Future] | None = None
        self._closing = False
        self._serving = False
        self.agent: Agent | None = None
        self._turn: asyncio.Task | None = None

        self.loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self.loop.run_forever, name="synth-ui-agent", daemon=True)
        self._loop_thread.start()
        self._queue: asyncio.Queue = self._call(self._make_queue())
        self._started: asyncio.Future = self.loop.create_future()
        self._runner = asyncio.run_coroutine_threadsafe(self._run(), self.loop)
        try:
            self._call(self._wait_started(), timeout=60)
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------ plumbing
    def _call(self, coro, timeout: float | None = 30):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    @staticmethod
    async def _make_queue() -> asyncio.Queue:
        return asyncio.Queue()

    async def _wait_started(self) -> None:
        await asyncio.shield(self._started)

    def _emit(self, event: dict) -> None:
        """Called from the loop thread with agent events (and by us)."""
        event = dict(event)
        if self.agent is not None and event.get("type") == "tool_end":
            urls = []
            for p in event.get("images") or []:
                p = Path(p)
                if p.parent == self.agent.image_dir and IMAGE_RE.match(p.name):
                    urls.append(f"/images/{p.name}")
            event["images"] = urls
        with self._cond:
            if event.get("type") == "turn_end":
                self.busy = False
                self.usage = dict(event.get("usage") or {})
            self._seq += 1
            event["seq"] = self._seq
            self._events.append(event)
            self._cond.notify_all()

    async def _confirm(self, request: dict) -> bool:
        fut = asyncio.get_running_loop().create_future()
        with self._lock:
            self._pending = (dict(request), fut)
        try:
            return bool(await fut)
        finally:
            with self._lock:
                if self._pending and self._pending[1] is fut:
                    self._pending = None

    async def _run(self) -> None:
        """Owns the agent: enter it, serve commands from the queue, restart on reset."""
        first = True
        done_reset: asyncio.Future | None = None  # answered once the *new* agent is up
        while True:
            session = f"web-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
            stop = False
            crash = None
            try:
                async with Agent(self.provider, self.ws, self._confirm, self._emit, session) as agent:
                    self.agent = agent
                    if first:
                        self._started.set_result(None)
                        first = False
                    if done_reset is not None and not done_reset.done():
                        done_reset.set_result(None)
                    done_reset = None
                    while True:
                        cmd, arg = await self._queue.get()
                        if cmd == "send":
                            self._turn = asyncio.create_task(self._do_turn(agent, arg))
                            await asyncio.wait([self._turn])
                            self._turn = None
                        elif cmd == "reset":
                            done_reset = arg
                            break
                        else:  # stop
                            stop = True
                            break
            except Exception as e:
                if first:
                    self._started.set_exception(e)
                    return
                traceback.print_exc()
                crash = f"the assistant stopped unexpectedly and was restarted: {e}"
                if done_reset is not None and not done_reset.done():
                    done_reset.set_result(None)
                    done_reset = None
                await asyncio.sleep(1)  # don't spin if the agent can't start
            if stop or self._closing:
                if done_reset and not done_reset.done():
                    done_reset.set_result(None)
                return
            with self._cond:
                self._events.clear()
                self.busy = False
                self.usage = {}
            self._emit({"type": "reset"})
            if crash:
                self._emit({"type": "error", "message": crash})

    async def _do_turn(self, agent: Agent, text: str) -> None:
        try:
            await agent.send(text)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # never leave the UI stuck in "busy"
            traceback.print_exc()
            self._emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
            self._emit({"type": "turn_end", "usage": dict(agent.usage)})
        finally:
            with self._lock:
                self.busy = False

    async def _cancel_turn(self) -> None:
        if self._turn is not None and not self._turn.done():
            self._turn.cancel()

    async def _reset(self) -> None:
        done = asyncio.get_running_loop().create_future()
        await self._cancel_turn()
        await self._queue.put(("reset", done))
        await done

    # ------------------------------------------------------------ public API (thread-safe)
    def submit(self, text: str) -> bool:
        with self._lock:
            if self.busy or self._closing:
                return False
            self.busy = True
        self._emit({"type": "user_text", "text": text})
        asyncio.run_coroutine_threadsafe(self._queue.put(("send", text)), self.loop)
        return True

    def approve(self, approved: bool) -> bool:
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None:
            return False
        fut = pending[1]
        self.loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(approved))
        return True

    def reset(self) -> None:
        self._call(self._reset(), timeout=60)

    def events_after(self, after: int, timeout: float = POLL_TIMEOUT) -> dict:
        with self._cond:
            replay = after > self._seq or bool(self._events and after < self._events[0]["seq"] - 1)
            if replay:
                after = 0
            self._cond.wait_for(lambda: self._seq > after or self._closing, timeout)
            events = [e for e in self._events if e["seq"] > after]
            return {"events": events, "last": self._seq, "busy": self.busy, "replay": replay}

    def state(self) -> dict:
        with self._lock:
            pending = dict(self._pending[0]) if self._pending else None
            return {
                "provider": getattr(self.provider, "name", "?"),
                "model": getattr(self.provider, "model", "?"),
                "workspace": str(self.ws.root),
                "session": self.agent.session if self.agent else None,
                "busy": self.busy,
                "pending_approval": pending,
                "usage": dict(self.usage),
                "last": self._seq,
            }

    def image_path(self, name: str) -> Path | None:
        agent = self.agent
        if agent is None or not IMAGE_RE.match(name):
            return None
        base = agent.image_dir.resolve()
        p = (base / name).resolve()
        return p if p.parent == base and p.is_file() else None

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # the browser went away mid-response; nothing to report
        super().handle_error(request, client_address)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        self._serving = True
        try:
            super().serve_forever(poll_interval)
        finally:
            self._serving = False

    def close(self) -> None:
        """Stop serving, end the agent session and the loop thread. Safe to call twice."""
        if self._closing and not self.loop.is_running():
            return
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if self._serving:
            self.shutdown()
        if self.loop.is_running():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._stop_agent(), self.loop)
                fut.result(15)
            except Exception:
                pass
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._loop_thread.join(5)
        self.server_close()

    async def _stop_agent(self) -> None:
        await self._cancel_turn()
        if self._pending:
            self._pending[1].cancel()
        await self._queue.put(("stop", None))
        if not self._runner.done():
            await asyncio.wait([asyncio.wrap_future(self._runner)], timeout=10)


class _Handler(BaseHTTPRequestHandler):
    server: ChatServer
    server_version = "synth-ui"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # keep the terminal quiet
        pass

    # -------------------------------------------------------------- helpers
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _guard(self, need_token: bool, allow_query_token: bool = False) -> bool:
        host = (self.headers.get("Host") or "").lower()
        if host not in self.server.allowed_hosts:
            self._json(403, {"error": "bad Host header"})
            return False
        if need_token:
            tok = self.headers.get(TOKEN_HEADER, "")
            if not tok and allow_query_token:
                tok = (parse_qs(urlsplit(self.path).query).get("token") or [""])[0]
            if not hmac.compare_digest(tok.encode(), self.server.token.encode()):
                self._json(403, {"error": "missing or wrong token: open the URL printed by `synth ui`"})
                return False
        return True

    def _body(self) -> dict | None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            self._json(413, {"error": "request body too large"})
            return None
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"error": "body must be JSON"})
            return None
        if not isinstance(data, dict):
            self._json(400, {"error": "body must be a JSON object"})
            return None
        return data

    # --------------------------------------------------------------- routes
    def do_GET(self) -> None:
        url = urlsplit(self.path)
        path = url.path
        if path in ("/", "/index.html"):
            if not self._guard(need_token=False):
                return
            body = (STATIC / "index.html").read_bytes()
            self._send(200, body, "text/html; charset=utf-8", {"Content-Security-Policy": CSP})
        elif path == "/api/state":
            if self._guard(True):
                self._json(200, self.server.state())
        elif path == "/api/events":
            if not self._guard(True):
                return
            q = parse_qs(url.query)
            try:
                after = int((q.get("after") or ["0"])[0])
                timeout = min(float((q.get("timeout") or [POLL_TIMEOUT])[0]), POLL_TIMEOUT)
            except ValueError:
                self._json(400, {"error": "bad query"})
                return
            self._json(200, self.server.events_after(after, max(timeout, 0.0)))
        elif path.startswith("/images/"):
            if not self._guard(True, allow_query_token=True):
                return
            p = self.server.image_path(path[len("/images/"):])
            if p is None:
                self._json(404, {"error": "no such image"})
                return
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            self._send(200, p.read_bytes(), ctype, {"Cache-Control": "private, max-age=3600"})
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            if self._guard(False):
                self._json(404, {"error": "not found"})

    do_HEAD = do_GET

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if not self._guard(True):
            return
        data = self._body()
        if data is None:
            return
        srv = self.server
        if path == "/api/message":
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                self._json(400, {"error": "text must be a non-empty string"})
            elif not srv.submit(text.strip()):
                self._json(409, {"error": "the assistant is still working on the previous message"})
            else:
                self._json(202, {"ok": True})
        elif path == "/api/approve":
            approved = data.get("approved")
            if not isinstance(approved, bool):
                self._json(400, {"error": "approved must be true or false"})
            elif not srv.approve(approved):
                self._json(409, {"error": "nothing is waiting for approval"})
            else:
                self._json(200, {"ok": True, "approved": approved})
        elif path == "/api/reset":
            srv.reset()
            self._json(200, {"ok": True, "session": srv.agent.session if srv.agent else None})
        else:
            self._json(404, {"error": "not found"})

    def do_OPTIONS(self) -> None:  # no CORS: refuse preflights
        self._json(405, {"error": "method not allowed"})

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS


def make_app(provider: Provider, workspace: Workspace, host: str = "127.0.0.1", port: int = 0,
             token: str | None = None) -> ChatServer:
    """Bind the server and start the agent (not serving yet). Run ``serve_forever()``
    (e.g. in a thread) and ``close()`` when done; ``.url`` includes the token."""
    return ChatServer(provider, workspace, host, port, token)


def serve_ui(provider: Provider, workspace: Workspace, host: str = "127.0.0.1", port: int = 0,
             open_browser: bool = True, ready: Callable[[str], None] | None = None) -> None:
    """Serve the chat UI until Ctrl+C. ``ready(url)`` is called once listening."""
    srv = make_app(provider, workspace, host, port)
    try:
        if ready is not None:
            ready(srv.url)
        else:
            print(f"Synthesizer chat: {srv.url}\n(Ctrl+C to stop)", file=sys.stderr)
        if open_browser:
            threading.Timer(0.3, lambda: webbrowser.open(srv.url)).start()
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
