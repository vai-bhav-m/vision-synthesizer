"""Local web chat UI (`synth ui`): HTTP API, event long-poll, approval flow and security."""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request

import pytest
import yaml

from synthesizer.agent.scripted import ScriptedProvider
from synthesizer.agent.web import make_app
from synthesizer.workspace import Workspace

SPEC = {
    "name": "tiny", "num_frames": 3,
    "objects": [{"name": "box", "category": "box", "source": {"primitive": "box"}, "size": 0.05}],
    "cameras": [{"name": "top", "type": "fixed", "position": [0, 0, 0.6]}],
}
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
       b"\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path / "ws")
    (w.root / "tiny.yaml").write_text(yaml.safe_dump(SPEC))
    return w


@pytest.fixture
def serve(ws):
    servers = []

    def start(steps):
        srv = make_app(ScriptedProvider(steps), ws)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return Client(srv)

    yield start
    for s in servers:
        s.close()


class Client:
    def __init__(self, srv):
        self.srv = srv
        self.base = f"http://127.0.0.1:{srv.port}"
        self.last = 0

    def request(self, method, path, body=None, token=True, headers=None):
        h = dict(headers or {})
        if token:
            h["X-Synth-Token"] = self.srv.token
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def events_until(self, kind, timeout=20):
        """Long-poll until an event of type ``kind`` arrives; returns all events seen."""
        seen, end = [], time.time() + timeout
        while time.time() < end:
            status, r = self.request("GET", f"/api/events?after={self.last}&timeout=5")
            assert status == 200
            self.last = r["last"]
            seen += r["events"]
            if any(e["type"] == kind for e in r["events"]):
                return seen
        raise AssertionError(f"no {kind} event; got {[e['type'] for e in seen]}")


def test_page_and_token_required(serve):
    c = serve(["hi"])
    status, page = c.request("GET", "/", token=False)
    assert status == 200 and b"<title>Synthesizer Chat</title>" in page
    assert c.srv.url.endswith(f"/?token={c.srv.token}") and "127.0.0.1" in c.srv.url
    for method, path, body in [("GET", "/api/state", None), ("GET", "/api/events?after=0", None),
                               ("POST", "/api/message", {"text": "hi"}), ("POST", "/api/approve", {"approved": True}),
                               ("POST", "/api/reset", {})]:
        assert c.request(method, path, body, token=False)[0] == 403, path
        assert c.request(method, path, body, headers={"X-Synth-Token": "wrong"}, token=False)[0] == 403, path
    status, state = c.request("GET", "/api/state")
    assert status == 200
    assert state["provider"] == "scripted" and state["model"] == "scripted"
    assert state["workspace"] == str(c.srv.ws.root) and state["busy"] is False and state["pending_approval"] is None


def test_bad_host_rejected(serve):
    c = serve(["hi"])
    for host in ["evil.example:%d" % c.srv.port, "127.0.0.1:1", "attacker.localhost"]:
        conn = http.client.HTTPConnection("127.0.0.1", c.srv.port, timeout=10)
        conn.request("GET", "/api/state", headers={"Host": host, "X-Synth-Token": c.srv.token})
        r = conn.getresponse()
        assert r.status == 403, host
        assert r.getheader("Access-Control-Allow-Origin") is None
        conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", c.srv.port, timeout=10)
    conn.request("GET", "/api/state", headers={"Host": f"localhost:{c.srv.port}", "X-Synth-Token": c.srv.token})
    assert conn.getresponse().status == 200


def test_message_round_trip(serve):
    c = serve([["Let me look.", ("list_templates", {})], "There are two templates."])
    assert c.request("POST", "/api/message", {"text": "  "})[0] == 400
    status, r = c.request("POST", "/api/message", {"text": "what templates are there?"})
    assert status == 202
    events = c.events_until("turn_end")
    types = [e["type"] for e in events]
    assert types == ["user_text", "assistant_text", "tool_start", "tool_end", "assistant_text", "turn_end"]
    assert [e["seq"] for e in events] == list(range(1, 7))
    assert events[3]["name"] == "list_templates" and not events[3]["is_error"] and "bin_picking" in events[3]["text"]
    assert events[5]["usage"] == {"input_tokens": 20, "output_tokens": 10}
    status, state = c.request("GET", "/api/state")
    assert state["busy"] is False and state["usage"]["output_tokens"] == 10
    # a fresh client replays the whole session
    status, r = c.request("GET", "/api/events?after=0&timeout=0")
    assert [e["type"] for e in r["events"]] == types
    # long-poll with nothing new times out empty
    status, r = c.request("GET", f"/api/events?after={c.last}&timeout=0.2")
    assert status == 200 and r["events"] == []


def test_images_served_and_traversal_rejected(serve, tmp_path):
    c = serve(["hi"])
    image_dir = c.srv.agent.image_dir
    image_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / "001_render_preview.png").write_bytes(PNG)
    (image_dir.parent / "secret.png").write_bytes(PNG)
    (c.srv.ws.root / "notes.txt").write_text("secret")

    # paths in events are rewritten to /images/<name>; anything outside image_dir is dropped
    c.srv._emit({"type": "tool_end", "id": "x", "name": "render_preview", "is_error": False, "text": "",
                 "images": [str(image_dir / "001_render_preview.png"), str(image_dir.parent / "secret.png")]})
    ev = c.events_until("tool_end")[-1]
    assert ev["images"] == ["/images/001_render_preview.png"]

    status, body = c.request("GET", "/images/001_render_preview.png")
    assert status == 200 and body == PNG
    assert c.request("GET", "/images/001_render_preview.png", token=False)[0] == 403
    # <img> can't send headers: the token may come as a query parameter for images only
    assert c.request("GET", f"/images/001_render_preview.png?token={c.srv.token}", token=False)[0] == 200
    assert c.request("GET", f"/api/state?token={c.srv.token}", token=False)[0] == 403

    for bad in ["../secret.png", "..%2Fsecret.png", "%2e%2e%2fsecret.png", "..%2F..%2Fnotes.txt",
                "missing.png", "notes.txt", ".hidden.png"]:
        conn = http.client.HTTPConnection("127.0.0.1", c.srv.port, timeout=10)
        conn.request("GET", "/images/" + bad, headers={"X-Synth-Token": c.srv.token})
        r = conn.getresponse()
        assert r.status in (403, 404), bad
        assert r.read() != PNG
        conn.close()


def test_approval_declined_and_busy(serve):
    c = serve([("start_generation", {"spec_name": "tiny", "user_approved": True}), "OK, what should change?"])
    assert c.request("POST", "/api/approve", {"approved": False})[0] == 409  # nothing pending
    assert c.request("POST", "/api/message", {"text": "go ahead"})[0] == 202
    events = c.events_until("approval_request")
    req = events[-1]
    assert req["spec_name"] == "tiny" and req["num_frames"] == 3 and req["cameras"] == 1 and req["images"] == 3
    assert req["output_dir"].endswith("tiny")

    status, state = c.request("GET", "/api/state")
    assert state["busy"] is True and state["pending_approval"]["spec_name"] == "tiny"
    status, r = c.request("POST", "/api/message", {"text": "another"})
    assert status == 409

    assert c.request("POST", "/api/approve", {"approved": "yes"})[0] == 400
    assert c.request("POST", "/api/approve", {"approved": False}) == (200, {"ok": True, "approved": False})
    events = c.events_until("turn_end")
    by_type = {e["type"]: e for e in events}
    assert by_type["approval_result"]["approved"] is False
    end = by_type["tool_end"]
    assert end["name"] == "start_generation" and end["is_error"] and "declined" in end["text"]
    assert by_type["assistant_text"]["text"] == "OK, what should change?"
    assert c.request("GET", "/api/state")[1]["pending_approval"] is None
    assert not list((c.srv.ws.root / "jobs").iterdir())  # nothing started


def test_reset_starts_new_session(serve):
    c = serve(["first reply", "second reply"])
    c.request("POST", "/api/message", {"text": "hello"})
    c.events_until("turn_end")
    old = c.srv.agent.session
    status, r = c.request("POST", "/api/reset", {})
    assert status == 200 and r["session"] != old
    events = c.events_until("reset")
    assert events[-1]["type"] == "reset"
    status, r = c.request("GET", "/api/events?after=0&timeout=0")
    assert [e["type"] for e in r["events"]] == ["reset"]
    assert c.request("POST", "/api/message", {"text": "again"})[0] == 202
    assert [e["type"] for e in c.events_until("turn_end")] == ["user_text", "assistant_text", "turn_end"]


def test_reset_while_waiting_for_approval(serve):
    c = serve([("start_generation", {"spec_name": "tiny", "user_approved": True}), "after reset"])
    c.request("POST", "/api/message", {"text": "go"})
    c.events_until("approval_request")
    assert c.request("POST", "/api/reset", {})[0] == 200
    state = c.request("GET", "/api/state")[1]
    assert state["busy"] is False and state["pending_approval"] is None
    assert not list((c.srv.ws.root / "jobs").iterdir())
