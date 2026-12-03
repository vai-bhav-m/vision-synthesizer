"""Client for a user-hosted image-to-3D server (SAM 3D Objects, TRELLIS, ...).

Synthesizer never runs the 3D-reconstruction model itself: the user hosts a
server implementing the small HTTP API in ``docs/image-to-3d-api.md`` (the
reference implementation is ``services/sam3d_server/server.py``) on a GPU box
or cloud VM, and this module talks to it with nothing but ``urllib``.

Typical use::

    from synthesizer.image_to_3d import image_to_3d
    meta = image_to_3d("mug.png", "assets/mug.glb")      # RGBA cut-out: alpha = mask
    meta = image_to_3d("mug.jpg", "assets/mug.glb", mask="mug_mask.png", options={"seed": 1})

Configuration: the server URL comes from the ``url`` argument or
``$SYNTH_IMAGE_TO_3D_URL``; the bearer token from ``token`` or
``$SYNTH_IMAGE_TO_3D_TOKEN``.

The returned mesh is glTF Y-up. Unless the server reports ``scale_known``,
it is normalised (fits a unit cube) and the caller must rescale it to the
object's real size.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Union

__all__ = [
    "ImageTo3DClient",
    "ImageTo3DError",
    "image_to_3d",
    "ENV_URL",
    "ENV_TOKEN",
    "API_VERSION",
]

ENV_URL = "SYNTH_IMAGE_TO_3D_URL"
ENV_TOKEN = "SYNTH_IMAGE_TO_3D_TOKEN"
API_VERSION = "1"
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_JOB_TIMEOUT_S = 1800.0

ImageInput = Union[str, os.PathLike, bytes]
ProgressFn = Callable[[float, str], None]

_SERVER_HINT = "python services/sam3d_server/server.py --engine mock --port 8765"


class ImageTo3DError(RuntimeError):
    """Any failure talking to, or reported by, the image-to-3D server.

    ``code`` is a short machine-readable string (the server's error code, or
    one of ``connection``, ``timeout``, ``bad_url``, ``mask_required``,
    ``job_failed``, ``protocol``); ``status`` is the HTTP status if any.
    """

    def __init__(self, message: str, code: str = "error", status: int | None = None, job_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.job_id = job_id


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _read_bytes(src: ImageInput, what: str) -> tuple[bytes, str]:
    if isinstance(src, (bytes, bytearray)):
        return bytes(src), f"{what}.png"
    p = Path(src).expanduser()
    if not p.is_file():
        raise ImageTo3DError(f"{what} file not found: {p}", code="bad_input")
    return p.read_bytes(), p.name


def _alpha_mask(image: bytes) -> bytes | None:
    """PNG mask (white = object) from the image's alpha channel, if it has a useful one."""
    from PIL import Image  # synthesizer already depends on Pillow

    try:
        img = Image.open(io.BytesIO(image))
        img.load()
    except Exception as exc:
        raise ImageTo3DError(f"cannot decode image: {exc}", code="bad_input") from exc
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if not has_alpha:
        return None
    alpha = img.convert("RGBA").getchannel("A")
    lo, hi = alpha.getextrema()
    if lo == 255:  # fully opaque: alpha carries no mask
        return None
    if hi <= 127:
        raise ImageTo3DError("the image's alpha channel is fully transparent; nothing to reconstruct",
                             code="empty_mask")
    mask = alpha.point(lambda a: 255 if a > 127 else 0, mode="L")
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    return buf.getvalue()


def _image_size(image: bytes) -> tuple[int, int] | None:
    try:
        from PIL import Image

        return Image.open(io.BytesIO(image)).size
    except Exception:
        return None


def _downscale(data: bytes, max_px: int, nearest: bool) -> bytes:
    from PIL import Image

    img = Image.open(io.BytesIO(data))
    img.load()
    w, h = img.size
    s = max_px / max(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))),
                     Image.NEAREST if nearest else Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _multipart(fields: dict[str, tuple[bytes, str | None, str]]) -> tuple[bytes, str]:
    """fields: name -> (data, filename or None, content type)."""
    boundary = "synth-" + uuid.uuid4().hex
    out = io.BytesIO()
    for name, (data, filename, ctype) in fields.items():
        out.write(f"--{boundary}\r\n".encode())
        disp = f'form-data; name="{name}"'
        if filename:
            safe = filename.replace('"', "_").replace("\r", "_").replace("\n", "_")
            disp += f'; filename="{safe}"'
        out.write(f"Content-Disposition: {disp}\r\nContent-Type: {ctype}\r\n\r\n".encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #


class ImageTo3DClient:
    """Thin, stdlib-only client for the image-to-3D API v1."""

    def __init__(self, url: str | None = None, token: str | None = None, timeout: float = DEFAULT_TIMEOUT_S):
        url = url or os.environ.get(ENV_URL)
        if not url:
            raise ImageTo3DError(
                f"no image-to-3D server configured: pass url=... or set ${ENV_URL} "
                f"(e.g. http://gpu-box:8765). To try it locally run: {_SERVER_HINT}",
                code="bad_url",
            )
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ImageTo3DError(f"invalid image-to-3D server URL {url!r}: expected http(s)://host:port",
                                 code="bad_url")
        base = url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        self.url = base
        self.token = token if token is not None else os.environ.get(ENV_TOKEN) or None
        self.timeout = timeout
        self._info: dict | None = None

    # low level ---------------------------------------------------------- #
    def _request(self, method: str, path: str, body: bytes | None = None,
                 ctype: str | None = None, accept_json: bool = True) -> tuple[bytes, dict]:
        url = f"{self.url}/v1{path}"
        headers = {"Accept": "application/json" if accept_json else "*/*",
                   "User-Agent": "synthesizer-image-to-3d/1"}
        if ctype:
            headers["Content-Type"] = ctype
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc, url) from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise ImageTo3DError(f"timed out after {self.timeout:g}s talking to {self.url}",
                                     code="timeout") from None
            if isinstance(reason, ConnectionRefusedError):
                msg = f"connection refused by {self.url}. Is your SAM 3D server running at {self.url}?"
            elif isinstance(reason, socket.gaierror):
                msg = f"cannot resolve host in {self.url} ({reason}). Check ${ENV_URL}."
            else:
                msg = f"cannot reach image-to-3D server at {self.url}: {reason}. Is it running?"
            raise ImageTo3DError(f"{msg} (start one with: {_SERVER_HINT})", code="connection") from None
        except (socket.timeout, TimeoutError):
            raise ImageTo3DError(f"timed out after {self.timeout:g}s talking to {self.url}", code="timeout") from None
        except (ConnectionError, OSError) as exc:
            raise ImageTo3DError(f"connection to {self.url} failed: {exc}. Is your SAM 3D server running?",
                                 code="connection") from None

    def _http_error(self, exc: urllib.error.HTTPError, url: str) -> ImageTo3DError:
        code, message = "http_error", ""
        try:
            payload = json.loads(exc.read().decode("utf-8"))
            code = payload["error"]["code"]
            message = payload["error"]["message"]
        except Exception:
            message = exc.reason or ""
        if exc.code == 401:
            hint = ("set the token with ${0}".format(ENV_TOKEN) if not self.token
                    else "the token was rejected; check ${0} matches the server's --token".format(ENV_TOKEN))
            return ImageTo3DError(f"401 Unauthorized from {self.url}: {hint}", code="unauthorized", status=401)
        if exc.code == 403:
            return ImageTo3DError(f"403 Forbidden from {self.url}: {message}", code=code, status=403)
        if exc.code == 404 and code == "http_error":
            return ImageTo3DError(f"{url} not found: is {self.url} an image-to-3D API v1 server?",
                                  code="not_found", status=404)
        return ImageTo3DError(f"server error {exc.code} ({code}): {message}", code=code, status=exc.code)

    def _json(self, method: str, path: str, **kw) -> dict:
        data, _ = self._request(method, path, **kw)
        try:
            return json.loads(data.decode("utf-8"))
        except ValueError as exc:
            raise ImageTo3DError(f"{self.url}{path} did not return JSON; is this an image-to-3D API server?",
                                 code="protocol") from exc

    # API ---------------------------------------------------------------- #
    def info(self, refresh: bool = False) -> dict:
        """``GET /v1/info``: model id, licence, device and capabilities."""
        if self._info is None or refresh:
            info = self._json("GET", "/info")
            if str(info.get("api_version")) != API_VERSION:
                raise ImageTo3DError(f"server speaks API version {info.get('api_version')!r}; "
                                     f"this client needs {API_VERSION!r}", code="protocol")
            self._info = info
        return self._info

    def submit(self, image: ImageInput, mask: ImageInput | None = None, options: dict | None = None) -> str:
        """``POST /v1/jobs``. Returns the job id.

        If ``mask`` is None and the image has an alpha channel, the mask is
        derived from alpha (> 127 = object). If there is still no mask and the
        server cannot segment from ``options["prompt"]``, raises
        :class:`ImageTo3DError` (code ``mask_required``).
        """
        options = dict(options or {})
        img_bytes, img_name = _read_bytes(image, "image")
        mask_bytes = None
        if mask is not None:
            mask_bytes, _ = _read_bytes(mask, "mask")
        else:
            mask_bytes = _alpha_mask(img_bytes)

        caps = self.info().get("capabilities", {})
        if mask_bytes is None:
            can_segment = caps.get("can_segment") or []
            if not can_segment:
                raise ImageTo3DError(
                    "no object mask: the image has no alpha channel and this server cannot segment. "
                    "Provide mask=<PNG, white = object, same size as the image>, or a PNG cut-out whose "
                    "alpha is the object (e.g. from SAM / SAM 3 or any background remover).",
                    code="mask_required",
                )
            if not options.get("prompt"):
                raise ImageTo3DError(
                    "no object mask: provide mask=..., an RGBA cut-out, or options['prompt'] "
                    f"(this server can segment from: {', '.join(can_segment)})",
                    code="mask_required",
                )

        max_px = caps.get("max_image_px")
        size = _image_size(img_bytes)
        if max_px and size and max(size) > max_px:
            img_bytes = _downscale(img_bytes, max_px, nearest=False)
            if mask_bytes is not None:
                mask_bytes = _downscale(mask_bytes, max_px, nearest=True)

        fields: dict[str, tuple[bytes, str | None, str]] = {
            "image": (img_bytes, img_name, "application/octet-stream"),
            "options": (json.dumps(options).encode(), None, "application/json"),
        }
        if mask_bytes is not None:
            fields["mask"] = (mask_bytes, "mask.png", "image/png")
        body, ctype = _multipart(fields)
        resp = self._json("POST", "/jobs", body=body, ctype=ctype)
        if "job_id" not in resp:
            raise ImageTo3DError(f"server reply lacks job_id: {resp}", code="protocol")
        return resp["job_id"]

    def status(self, job_id: str) -> dict:
        """``GET /v1/jobs/{id}``: state, progress, message, error, result metadata."""
        return self._json("GET", f"/jobs/{urllib.parse.quote(job_id)}")

    def result(self, job_id: str, out_path: str | os.PathLike, name: str | None = None) -> Path:
        """Download the result (or a named extra file) to ``out_path``."""
        path = f"/jobs/{urllib.parse.quote(job_id)}/" + (f"files/{urllib.parse.quote(name)}" if name else "result")
        data, headers = self._request("GET", path, accept_json=False)
        want = {k.lower(): v for k, v in headers.items()}.get("x-content-sha256")
        if want and hashlib.sha256(data).hexdigest() != want:
            raise ImageTo3DError("downloaded result is corrupt (sha256 mismatch); retry", code="protocol", job_id=job_id)
        out = Path(out_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, out)
        return out

    def cancel(self, job_id: str) -> dict:
        """``DELETE /v1/jobs/{id}`` (optional in the contract)."""
        return self._json("DELETE", f"/jobs/{urllib.parse.quote(job_id)}")

    def wait(self, job_id: str, poll_s: float = 2.0, timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
             on_progress: ProgressFn | None = None) -> dict:
        """Poll until the job finishes. Returns the final status dict."""
        deadline = time.monotonic() + timeout_s
        last = None
        while True:
            st = self.status(job_id)
            key = (st.get("state"), st.get("progress"), st.get("message"))
            if on_progress and key != last:
                on_progress(float(st.get("progress") or 0.0), str(st.get("message") or st.get("state")))
            last = key
            state = st.get("state")
            if state == "succeeded":
                return st
            if state in ("failed", "cancelled"):
                err = st.get("error") or {}
                raise ImageTo3DError(
                    f"image-to-3D job {job_id} {state}: {err.get('message') or st.get('message') or 'no details'}",
                    code=err.get("code", "job_failed") if state == "failed" else "cancelled",
                    job_id=job_id,
                )
            if time.monotonic() >= deadline:
                raise ImageTo3DError(
                    f"image-to-3D job {job_id} still {state} after {timeout_s:g}s "
                    f"(progress {st.get('progress', 0):.0%}). It may still finish on the server: "
                    f"fetch it later with ImageTo3DClient.result({job_id!r}, ...) or raise timeout_s.",
                    code="timeout", job_id=job_id,
                )
            time.sleep(max(0.0, min(poll_s, deadline - time.monotonic())))

    def image_to_3d(self, image: ImageInput, out_path: str | os.PathLike, mask: ImageInput | None = None,
                    options: dict | None = None, poll_s: float = 2.0,
                    timeout_s: float = DEFAULT_JOB_TIMEOUT_S, on_progress: ProgressFn | None = None) -> dict:
        """Submit, wait, download to ``out_path`` and write ``<out_path>.json`` provenance.

        Returns the provenance dict (also written to the sidecar), which
        includes ``path``, ``sidecar``, ``scale_known``, ``units``,
        ``bbox_min``/``bbox_max`` and the server's ``result`` metadata.
        """
        img_bytes, img_name = _read_bytes(image, "image")
        info = self.info()
        job_id = self.submit(image, mask=mask, options=options)
        st = self.wait(job_id, poll_s=poll_s, timeout_s=timeout_s, on_progress=on_progress)
        out = self.result(job_id, out_path)
        res = st.get("result") or {}
        if res.get("sha256") and hashlib.sha256(out.read_bytes()).hexdigest() != res["sha256"]:
            raise ImageTo3DError("downloaded result does not match the server's sha256", code="protocol",
                                 job_id=job_id)
        sidecar = out.with_name(out.name + ".json")
        prov = {
            "path": str(out),
            "sidecar": str(sidecar),
            "generator": "synthesizer.image_to_3d",
            "api_version": API_VERSION,
            "server_url": self.url,
            "server": info.get("server"),
            "engine": info.get("engine"),
            "model": info.get("model"),
            "licence": info.get("licence"),
            "device": info.get("device"),
            "job_id": job_id,
            "input_image": {
                "name": img_name if isinstance(image, (str, os.PathLike)) else None,
                "sha1": hashlib.sha1(img_bytes).hexdigest(),
            },
            "input_mask_sha1": (hashlib.sha1(_read_bytes(mask, "mask")[0]).hexdigest() if mask is not None else None),
            "mask_source": "explicit" if mask is not None else "alpha_or_server",
            "options": st.get("options", options or {}),
            "format": res.get("format"),
            "units": res.get("units"),
            "frame": res.get("frame"),
            "up_axis": res.get("up_axis"),
            "scale_known": bool(res.get("scale_known", False)),
            "bbox_min": res.get("bbox_min"),
            "bbox_max": res.get("bbox_max"),
            "pose": res.get("pose"),
            "result": res,
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        sidecar.write_text(json.dumps(prov, indent=2) + "\n")
        return prov


def image_to_3d(image: ImageInput, out_path: str | os.PathLike, *, mask: ImageInput | None = None,
                options: dict | None = None, url: str | None = None, token: str | None = None,
                poll_s: float = 2.0, timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
                request_timeout_s: float = DEFAULT_TIMEOUT_S,
                on_progress: ProgressFn | None = None) -> dict[str, Any]:
    """One-call entry point for the CLI / MCP tool.

    Turns ``image`` (path or bytes) into a GLB at ``out_path`` via the server at
    ``url`` (default ``$SYNTH_IMAGE_TO_3D_URL``) and writes ``<out_path>.json``.
    Returns the provenance dict. Raises :class:`ImageTo3DError` with an
    actionable message on any failure.
    """
    client = ImageTo3DClient(url, token=token, timeout=request_timeout_s)
    return client.image_to_3d(image, out_path, mask=mask, options=options, poll_s=poll_s,
                              timeout_s=timeout_s, on_progress=on_progress)


def rescale_glb(path: str | os.PathLike, longest_side_m: float) -> dict:
    """Scale a GLB so its longest side is ``longest_side_m`` metres.

    Image-to-3D models return shape without metric size (``scale_known`` is
    false), so the user's real size is applied here. Updates the provenance
    sidecar when present and returns it."""
    import trimesh

    path = Path(path)
    scene = trimesh.load(str(path), force="scene")
    longest = float(max(scene.extents))
    if longest <= 0:
        raise ImageTo3DError(f"{path}: empty mesh, cannot rescale", code="protocol")
    scene.apply_scale(longest_side_m / longest)
    path.write_bytes(scene.export(file_type="glb"))
    sidecar = path.with_name(path.name + ".json")
    meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    meta.update({"units": "m", "scale_known": True, "rescaled_longest_side_m": longest_side_m})
    if sidecar.is_file():
        sidecar.write_text(json.dumps(meta, indent=2))
    return meta
