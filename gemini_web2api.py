#!/usr/bin/env python3
"""gemini-web2api - Gemini Web to OpenAI & Anthropic API proxy."""
import argparse
import base64
import binascii
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Optional

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

__version__ = "1.1.0"

# ─── Configuration & Models ──────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "port": 8081,
    "host": "0.0.0.0",
    "retry_attempts": 3,
    "retry_delay_sec": 2,
    "request_timeout_sec": 180,
    "gemini_bl": "boq_assistant-bard-web-server_20260716.08_p0",
    "auth_user": None,
    "xsrf_token": None,
    "default_model": "gemini-3.6-flash",
    "log_requests": True,
    "cookie_file": None,
    "proxy": None,
    "api_keys": [],
    "temporary_chats": False,
}

CONFIG = dict(DEFAULT_CONFIG)

MODELS = {
    "gemini-helium": {"mode": 1, "think": 3, "desc": "Everyday help (Helium, Low thinking)"},
    "gemini-neon": {"mode": 2, "think": 1, "desc": "Deeper analysis (Neon, High thinking)"},
    "gemini-hydrogen": {"mode": 2, "think": 1, "desc": "Alias for Thinking mode (mode=2, High thinking)"},
    "gemini-carbon": {"mode": 3, "think": 1, "desc": "Alias for Pro / Carbon mode (mode=3, requires Carbon access)"},
    "gemini-4-hydrogen": {"mode": 3, "think": 4, "desc": "Alias for Pro mode (requires Pro cookie)"},
    "gemini-4-hydrogen-thinking": {"mode": 2, "think": 0, "desc": "Alias for Thinking mode"},
    "gemini-4-neon": {"mode": 1, "think": 4, "desc": "Alias for Fast mode"},
    "gemini-3.7-flash": {"mode": 1, "think": 4, "desc": "Latest all-around model (Gemini 3.7 Flash)"},
    "gemini-3.6-flash": {"mode": 1, "think": 4, "desc": "All-around model (Gemini 3.6 Flash)"},
    "gemini-3.5-flash": {"mode": 1, "think": 4, "desc": "Alias for gemini-3.6-flash (backend upgraded)"},
    "gemini-3.5-flash-thinking": {"mode": 2, "think": 0, "desc": "Deep thinking mode, longest output (~20k chars)"},
    "gemini-3.1-pro": {"mode": 3, "think": 4, "desc": "Pro model (requires cookie for real routing)"},
    "gemini-auto": {"mode": 4, "think": 4, "desc": "Auto model selection"},
    "gemini-3.5-flash-thinking-lite": {"mode": 5, "think": 0, "desc": "Dynamic thinking with adaptive depth"},
    "gemini-flash-lite": {"mode": 6, "think": 4, "desc": "Lightweight fast model"},
}

ANTHROPIC_MODELS = [
    ("claude-opus-5-6", "Claude Opus 5.6", "gemini-carbon"),
    ("claude-opus-5-5", "Claude Opus 5.5", "gemini-carbon"),
    ("claude-fable-5-2", "Claude Fable 5.2", "gemini-4-hydrogen-thinking"),
    ("claude-sonnet-5-6", "Claude Sonnet 5.6", "gemini-neon"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5", "gemini-neon"),
    ("claude-sonnet-5", "Claude Sonnet 5", "gemini-neon"),
    ("claude-haiku-5-5", "Claude Haiku 5.5", "gemini-helium"),
]

ANTHROPIC_MODEL_MAP = {
    **{aid: gmodel for aid, _, gmodel in ANTHROPIC_MODELS},
    "claude-opus-5": "gemini-carbon",
    "claude-haiku-5-6": "gemini-helium",
    "claude-opus-4-6": "gemini-4-hydrogen-thinking",
    "claude-sonnet-4-6": "gemini-4-hydrogen",
    "claude-haiku-4-5-20251001": "gemini-4-neon",
    "claude-opus-4-5-hydrogen-thinking": "gemini-4-hydrogen-thinking",
    "claude-sonnet-4-5-hydrogen": "gemini-4-hydrogen",
    "claude-sonnet-4-5-20250929": "gemini-3.7-flash",
    "claude-haiku-4-5-neon": "gemini-4-neon",
}

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def log(msg: str):
    if CONFIG["log_requests"]:
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        sys.stderr.flush()


# ─── Shared Keep-Alive HTTP Client ───────────────────────────────────────────

_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT_STATE = {"client": None, "proxy": None, "timeout": None}


class _NoOpCookies(httpx.Cookies if HAS_HTTPX else object):
    def extract_cookies(self, response):
        return


def _get_http_client():
    """Return a shared thread-safe keep-alive httpx.Client."""
    if not HAS_HTTPX:
        raise RuntimeError("httpx is required (pip install httpx)")
    proxy = CONFIG.get("proxy")
    timeout = CONFIG.get("request_timeout_sec", 180)
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENT_STATE["client"]
        if client is None or _HTTP_CLIENT_STATE["proxy"] != proxy or _HTTP_CLIENT_STATE["timeout"] != timeout:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            _HTTP_CLIENT_STATE["client"] = httpx.Client(
                proxy=proxy,
                timeout=timeout,
                verify=True,
                cookies=_NoOpCookies(),
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=40, keepalive_expiry=60),
            )
            _HTTP_CLIENT_STATE["proxy"] = proxy
            _HTTP_CLIENT_STATE["timeout"] = timeout
        return _HTTP_CLIENT_STATE["client"]


# ─── Cookie & Auth Management ────────────────────────────────────────────────

_COOKIE_ROTATE_LOCK = threading.Lock()
_COOKIE_ROTATE_INTERVAL_SEC = 540
_COOKIE_ROTATE_STATE = {"last_ts": 0.0, "rotating": False}

_COOKIE_CACHE_LOCK = threading.Lock()
_COOKIE_FILE_CACHE = {"key": None, "val": ("", None, None, None)}


def _merge_set_cookies(cookie_str: str, set_cookie_headers: list) -> tuple:
    """Merge Set-Cookie header values into an existing Cookie header string."""
    jar = {}
    for part in (cookie_str or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            jar[k.strip()] = v.strip()
    updated = []
    for hdr in (set_cookie_headers or []):
        kv = hdr.split(";", 1)[0].strip()
        if "=" in kv:
            k, v = kv.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and v and v.lower() != "deleted":
                jar[k] = v
                updated.append(k)
    return "; ".join(f"{k}={v}" for k, v in jar.items()), updated


def rotate_cookies_if_needed(force: bool = False) -> bool:
    """Refresh short-lived Google session cookies via Chrome (macOS) or RotateCookies."""
    cookie_file = CONFIG.get("cookie_file")
    if not cookie_file or not os.path.exists(cookie_file) or not HAS_HTTPX:
        return False
    now = time.time()
    with _COOKIE_ROTATE_LOCK:
        if _COOKIE_ROTATE_STATE["rotating"]:
            return False
        if not force and (now - _COOKIE_ROTATE_STATE["last_ts"] < _COOKIE_ROTATE_INTERVAL_SEC):
            return False
        _COOKIE_ROTATE_STATE["rotating"] = True
        _COOKIE_ROTATE_STATE["last_ts"] = now
    try:
        if sys.platform == "darwin":
            sync_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sync_chrome_cookies.py")
            if os.path.isfile(sync_script):
                try:
                    import importlib.util as _ilu
                    _spec = _ilu.spec_from_file_location("sync_chrome_cookies", sync_script)
                    _mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    if _mod.sync_from_chrome(cookie_file):
                        log("Chrome cookies synced successfully")
                        return True
                except Exception as _ce:
                    log(f"Chrome cookie sync skipped: {_ce}")
        with open(cookie_file, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw.startswith("{"):
            return False
        data = json.loads(raw)
        cookie_str = data.get("cookie", "")
        if not cookie_str:
            return False
        resp = _get_http_client().post(
            "https://accounts.google.com/RotateCookies",
            headers={"Content-Type": "application/json", "Cookie": cookie_str, "User-Agent": _UA},
            content='[000,"-0000000000000000000"]',
            timeout=15,
        )
        if resp.status_code != 200:
            log(f"RotateCookies returned HTTP {resp.status_code}")
            return False
        merged, updated = _merge_set_cookies(cookie_str, resp.headers.get_list("set-cookie"))
        if not updated:
            return False
        data["cookie"] = merged
        with open(cookie_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        try:
            os.chmod(cookie_file, 0o600)
        except OSError:
            pass
        log(f"RotateCookies updated {len(updated)} cookie(s): {', '.join(updated)}")
        return True
    except Exception as e:
        log(f"RotateCookies error: {e}")
        return False
    finally:
        with _COOKIE_ROTATE_LOCK:
            _COOKIE_ROTATE_STATE["rotating"] = False


def load_cookie() -> tuple:
    """Load cookie from file (mtime-cached). Triggers background rotation when due."""
    cookie_file = CONFIG.get("cookie_file")
    if not cookie_file or not os.path.exists(cookie_file):
        return "", None
    if CONFIG.get("auto_rotate_cookies", True):
        now = time.time()
        with _COOKIE_ROTATE_LOCK:
            due = (not _COOKIE_ROTATE_STATE["rotating"]) and (now - _COOKIE_ROTATE_STATE["last_ts"] >= _COOKIE_ROTATE_INTERVAL_SEC)
        if due:
            threading.Thread(target=rotate_cookies_if_needed, daemon=True).start()
    try:
        st = os.stat(cookie_file)
        cache_key = (cookie_file, st.st_mtime_ns, st.st_size)
        with _COOKIE_CACHE_LOCK:
            if _COOKIE_FILE_CACHE["key"] == cache_key:
                cookie_str, sapisid, xsrf, bl = _COOKIE_FILE_CACHE["val"]
                if xsrf:
                    CONFIG["xsrf_token"] = xsrf
                if bl:
                    CONFIG["gemini_bl"] = bl
                return cookie_str, sapisid
        with open(cookie_file, "r", encoding="utf-8") as f:
            content = f.read().strip()
        xsrf = bl = None
        if content.startswith("{"):
            data = json.loads(content)
            cookie_str = data.get("cookie", "")
            sapisid = data.get("sapisid", "") or None
            xsrf = data.get("xsrf_token") or None
            bl = data.get("gemini_bl") or None
        else:
            cookie_str = content
            pairs = dict(p.split("=", 1) for p in cookie_str.split("; ") if "=" in p)
            sapisid = pairs.get("SAPISID", "") or None
        with _COOKIE_CACHE_LOCK:
            _COOKIE_FILE_CACHE["key"] = cache_key
            _COOKIE_FILE_CACHE["val"] = (cookie_str, sapisid, xsrf, bl)
        if xsrf:
            CONFIG["xsrf_token"] = xsrf
        if bl:
            CONFIG["gemini_bl"] = bl
        return cookie_str, sapisid
    except Exception as e:
        log(f"Cookie load error: {e}")
        return "", None


def make_sapisidhash(sapisid: str) -> str:
    ts = int(time.time())
    h = hashlib.sha1(f"{ts} {sapisid} https://gemini.google.com".encode()).hexdigest()
    return f"SAPISIDHASH {ts}_{h}"


def account_prefix() -> str:
    auth_user = CONFIG.get("auth_user")
    return "" if auth_user is None or auth_user == "" else f"/u/{auth_user}"


def apply_chat_persistence_flags(inner: list) -> None:
    if CONFIG.get("temporary_chats", False):
        inner[41] = [1]
        inner[45] = 1
    else:
        inner[41] = [2]


_BL_RE = re.compile(r"boq_(?:gemini-web-uiserver|assistant-bard-web-server)_[0-9._p]+")


def fetch_latest_bl() -> Optional[str]:
    """Fetch the latest gemini_bl from gemini.google.com page."""
    try:
        resp = _get_http_client().get(
            "https://gemini.google.com/app",
            headers={"User-Agent": _UA},
            follow_redirects=True,
            timeout=15,
        )
        m = _BL_RE.search(resp.text)
        if m:
            return m.group(0)
    except Exception as e:
        log(f"BL auto-update fetch failed: {e}")
    return None


def update_bl_if_needed() -> bool:
    new_bl = fetch_latest_bl()
    if new_bl and new_bl != CONFIG["gemini_bl"]:
        log(f"BL auto-updated: {CONFIG['gemini_bl']} -> {new_bl}")
        CONFIG["gemini_bl"] = new_bl
        return True
    return False


# ─── Multimodal Image Upload & Download ──────────────────────────────────────

_PAGE_TOKENS_CACHE = {"tokens": {}, "ts": 0.0}
_IMAGE_UPLOAD_CACHE = {}
_IMAGE_UPLOAD_CACHE_LOCK = threading.Lock()
_IMAGE_UPLOAD_CACHE_TTL = 43200  # 12h


def _cached_page_tokens() -> dict:
    now = time.time()
    if now - _PAGE_TOKENS_CACHE["ts"] > 600:
        headers = {"User-Agent": _UA}
        cookie_str, sapisid = load_cookie()
        if cookie_str:
            headers["Cookie"] = cookie_str
        if sapisid:
            headers["Authorization"] = make_sapisidhash(sapisid)
        try:
            html = _get_http_client().get("https://gemini.google.com/app", headers=headers, follow_redirects=True, timeout=20).text
            tokens = {}
            for key, pat in [("push_id", r'"qKIAYe":"([^"]+)"'), ("pctx", r'"Ylro7b":"([^"]+)"'), ("at", r'"thykhd":"([^"]+)"')]:
                m = re.search(pat, html)
                if m:
                    tokens[key] = m.group(1)
            _PAGE_TOKENS_CACHE["tokens"] = tokens
        except Exception as e:
            log(f"Page token fetch failed: {e}")
        _PAGE_TOKENS_CACHE["ts"] = now
    return _PAGE_TOKENS_CACHE["tokens"]


def detect_image_mime(image_bytes: bytes, fallback: str = "image/png") -> str:
    if not isinstance(image_bytes, bytes):
        return fallback
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if len(image_bytes) >= 12 and image_bytes[4:8] == b"ftyp":
        brand = image_bytes[8:12]
        if brand in (b"avif", b"avis"):
            return "image/avif"
        if brand in (b"heic", b"heix", b"hevc", b"hevx"):
            return "image/heic"
    return fallback


def fetch_image_bytes(url: str) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return b""
    try:
        return _get_http_client().get(url, headers={"User-Agent": _UA}, follow_redirects=True, timeout=30).content
    except Exception as e:
        log(f"Image fetch failed: {e}")
        return b""


def upload_image(image_bytes: bytes, filename: str = "image.png", mime_type: str = "image/png") -> str:
    tokens = _cached_page_tokens()
    cookie_str, sapisid = load_cookie()
    client = _get_http_client()
    start_headers = {
        "Push-ID": tokens.get("push_id", "feeds/mcudyrk2a4khkz"),
        "X-Tenant-Id": "bard-storage",
        "X-Client-Pctx": tokens.get("pctx", "CgcSBWjK7pYx"),
        "X-Goog-Upload-Header-Content-Length": str(len(image_bytes)),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
        "User-Agent": _UA,
    }
    if cookie_str:
        start_headers["Cookie"] = cookie_str
    if sapisid:
        start_headers["Authorization"] = make_sapisidhash(sapisid)
    r1 = client.post("https://content-push.googleapis.com/upload/", content=b"", headers=start_headers, timeout=30)
    r1.raise_for_status()
    upload_url = r1.headers.get("X-Goog-Upload-URL") or r1.headers.get("x-goog-upload-url")
    if not upload_url:
        raise RuntimeError("No upload URL in response headers")
    r2 = client.post(
        upload_url,
        content=image_bytes,
        headers={
            "X-Goog-Upload-Command": "upload, finalize",
            "X-Goog-Upload-Offset": "0",
            "Content-Type": "application/octet-stream",
            "User-Agent": _UA,
        },
        timeout=60,
    )
    r2.raise_for_status()
    file_ref = r2.text.strip()
    if not file_ref.startswith("/"):
        raise RuntimeError(f"Invalid file reference: {file_ref[:100]}")
    log(f"Image uploaded: {filename} -> {file_ref[:40]}...")
    return file_ref


def upload_images(images: list) -> Optional[list]:
    """Upload parsed image parts and return Gemini file references (with SHA-256 cache)."""
    if not images:
        return None
    file_refs = []
    now = time.time()
    for item in images:
        if not (isinstance(item, tuple) and len(item) == 2):
            continue
        data, mime = item
        if isinstance(data, str):
            data = fetch_image_bytes(data)
            mime = mime or "image/png"
        if not data:
            raise RuntimeError("image fetch failed")
        digest = hashlib.sha256(data).hexdigest()
        with _IMAGE_UPLOAD_CACHE_LOCK:
            cached = _IMAGE_UPLOAD_CACHE.get(digest)
            if cached and (now - cached[1] < _IMAGE_UPLOAD_CACHE_TTL):
                file_refs.append(cached[0])
                continue
        mime = detect_image_mime(data, mime or "image/png")
        try:
            ref = upload_image(data, "image.png", mime or "image/png")
            with _IMAGE_UPLOAD_CACHE_LOCK:
                if len(_IMAGE_UPLOAD_CACHE) > 256:
                    _IMAGE_UPLOAD_CACHE.clear()
                _IMAGE_UPLOAD_CACHE[digest] = (ref, now)
            file_refs.append(ref)
        except Exception as e:
            raise RuntimeError(f"image upload failed: {e}") from e
    return file_refs or None


# ─── Gemini Upstream Streaming Engine ────────────────────────────────────────

_TRANSIENT_GEMINI_ERR = "I seem to be encountering an error. Can I try something else for you?"
_TRANSIENT_GEMINI_ERRS = (
    _TRANSIENT_GEMINI_ERR,
    "I'm having a hard time fulfilling your request. Can I help you with something else instead?",
    "I encountered an error doing what you asked. Could you try again?",
    "Something went wrong. Please try again.",
)
_TRANSIENT_ERR_RE = re.compile(r"^I encountered an error\b.*\btry again\??$", re.IGNORECASE)


def _is_transient_gemini_error(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if any(err in s for err in _TRANSIENT_GEMINI_ERRS):
        return True
    return len(s) <= 120 and bool(_TRANSIENT_ERR_RE.match(s))

_UPSTREAM_PACE_LOCK = threading.Lock()
_UPSTREAM_LAST_CALL_TS = 0.0
_UPSTREAM_MIN_GAP_SEC = 1.5
_BARD_THROTTLE_CODES = {"1095", "1050", "1007", "429"}
_BARD_ERR_RE = re.compile(r'BardErrorInfo"?,?\s*\[(\d+)')


def _wait_upstream_pacing():
    global _UPSTREAM_LAST_CALL_TS
    with _UPSTREAM_PACE_LOCK:
        now = time.monotonic()
        wait = _UPSTREAM_MIN_GAP_SEC - (now - _UPSTREAM_LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _UPSTREAM_LAST_CALL_TS = time.monotonic()


def _compute_stream_delta(prev_text: str, current_text: str) -> tuple[str, str]:
    """Return (delta, next_prev) only when current_text extends prev_text."""
    if not current_text:
        return "", prev_text
    if not prev_text:
        return current_text, current_text
    if current_text.startswith(prev_text):
        return current_text[len(prev_text):], current_text
    if prev_text.startswith(current_text):
        return "", prev_text
    log(f"Stream non-prefix replacement ignored (prev={len(prev_text)} chars, cur={len(current_text)} chars)")
    return "", prev_text


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _extract_non_prefix_continuation(prev_text: str, rewritten_text: str) -> tuple[str, bool]:
    """Recover dropped text when Gemini Web rewrites an earlier prefix mid-stream."""
    if not rewritten_text or len(rewritten_text) <= len(prev_text):
        return "", False
    if not prev_text:
        return rewritten_text, False

    tail_src = prev_text.rstrip()
    for n in (80, 48, 28, 16):
        if len(tail_src) < n:
            continue
        anchor = tail_src[-n:]
        idx = rewritten_text.find(anchor)
        if idx != -1:
            after = rewritten_text[idx + len(anchor):]
            return (after, False) if after.strip() else ("", False)

    last_line = prev_text.split("\n")[-1].strip()
    if len(last_line) >= 16:
        idx = rewritten_text.find(last_line[:min(len(last_line), 40)])
        if idx != -1:
            line_end = rewritten_text.find("\n", idx)
            if line_end != -1:
                after = rewritten_text[line_end:]
                return (after, False) if after.strip() else ("", False)

    lcp = _longest_common_prefix_len(prev_text, rewritten_text)
    if lcp >= min(len(prev_text), 40) or lcp >= int(len(prev_text) * 0.5):
        next_nl = rewritten_text.find("\n", max(0, len(prev_text) - 10))
        resume = next_nl if next_nl != -1 else len(prev_text)
        after = rewritten_text[resume:]
        return (after, False) if after.strip() else ("", False)

    if len(rewritten_text) >= len(prev_text) + 80 or len(rewritten_text) >= int(len(prev_text) * 1.25):
        return rewritten_text, True
    return "", False


_THINK_TAG_RE = re.compile(r"<(think|thought)>(.*?)</\1>\s*", re.DOTALL | re.IGNORECASE)


def split_thinking_blocks(text: str) -> tuple[str, str]:
    """Extract <think>/<thought> blocks from text into (thinking, visible_text)."""
    if not text or ("<think" not in text.lower() and "<thought" not in text.lower()):
        return "", text
    parts = []

    def _collect(match):
        body = match.group(2).strip()
        if body:
            parts.append(body)
        return ""

    visible = _THINK_TAG_RE.sub(_collect, text).lstrip("\r\n")
    return "\n\n".join(parts), visible


def _build_stream_request(prompt: str, model_id: int, think_mode: int, file_refs: list = None):
    cookie_str, sapisid = load_cookie()
    inner = [None] * 80
    if file_refs:
        refs = [[[ref, 1], "image.png"] for ref in file_refs]
        inner[0] = [prompt, 0, None, refs, None, None, 0]
    else:
        inner[0] = [prompt, 0, None, None, None, None, 0]
    inner[1] = ["en"]
    inner[2] = ["", "", "", None, None, None, None, None, None, ""]
    inner[6] = [0]
    inner[7] = 1
    inner[10] = 1
    inner[11] = 0
    inner[17] = [[think_mode]]
    inner[18] = 0
    inner[30] = [4]
    apply_chat_persistence_flags(inner)
    inner[53] = 0
    inner[59] = str(uuid.uuid4())
    inner[61] = []
    inner[68] = 1
    inner[79] = model_id

    params = {"f.req": json.dumps([None, json.dumps(inner)])}
    if CONFIG.get("xsrf_token"):
        params["at"] = CONFIG["xsrf_token"]
    body = urllib.parse.urlencode(params)
    reqid = int(time.time()) % 1000000
    prefix = account_prefix()
    url = (
        f"https://gemini.google.com{prefix}/_/BardChatUi/data/"
        "assistant.lamda.BardFrontendService/StreamGenerate"
        f"?bl={CONFIG['gemini_bl']}&hl=en&_reqid={reqid}&rt=c"
    )
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": "https://gemini.google.com",
        "Referer": f"https://gemini.google.com{prefix}/app",
        "X-Same-Domain": "1",
        "User-Agent": _UA,
    }
    if prefix:
        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])
    if cookie_str:
        headers["Cookie"] = cookie_str
    if sapisid:
        headers["Authorization"] = make_sapisidhash(sapisid)
    return url, headers, body


def gemini_stream_generate_iter(prompt: str, model_id: int, think_mode: int, file_refs: list = None):
    """Send prompt and yield incremental text deltas using shared keep-alive httpx streaming."""
    client = _get_http_client()
    max_attempts = max(1, CONFIG["retry_attempts"])
    max_err_len = max(len(e) for e in _TRANSIENT_GEMINI_ERRS)

    for attempt in range(max_attempts):
        url, headers, body = _build_stream_request(prompt, model_id, think_mode, file_refs)
        prev_text = ""
        latest_tool_draft = ""
        latest_non_prefix = ""
        lead_buf = ""
        lead_flushed = False
        should_retry = False
        gg_dl_urls = []
        retry_delay = CONFIG["retry_delay_sec"]

        try:
            _wait_upstream_pacing()
            with client.stream("POST", url, content=body, headers=headers) as resp:
                resp.raise_for_status()
                buf = ""
                for chunk in resp.iter_text():
                    buf += chunk
                    if "BardErrorInfo" in buf:
                        m = _BARD_ERR_RE.search(buf)
                        if m:
                            code = m.group(1)
                            if code in _BARD_THROTTLE_CODES and not lead_flushed and attempt < max_attempts - 1:
                                retry_delay = 4 * (2 ** attempt)
                                log(f"Stream retry {attempt+1}/{max_attempts}: BardErrorInfo [{code}], backoff {retry_delay}s")
                                should_retry = True
                                break
                            raise RuntimeError(f"Gemini upstream rejected request: BardErrorInfo [{code}]")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        if "googleusercontent.com/" in line:
                            gg_dl_urls.extend(_GG_DL_URL_RE.findall(line))
                        if '"wrb.fr"' not in line or len(line) < 200:
                            continue
                        try:
                            arr = json.loads(line)
                            inner_str = arr[0][2]
                            if not inner_str or len(inner_str) < 50:
                                continue
                            inner2 = json.loads(inner_str)
                            if isinstance(inner2, list) and len(inner2) > 4 and inner2[4]:
                                for part in inner2[4]:
                                    if isinstance(part, list) and len(part) > 1 and isinstance(part[1], list):
                                        for t in part[1]:
                                            if not isinstance(t, str):
                                                continue
                                            if "```tool_call" in t and len(t) >= len(latest_tool_draft):
                                                latest_tool_draft = t
                                            delta, next_prev = _compute_stream_delta(prev_text, t)
                                            if not delta and t and prev_text and not prev_text.startswith(t) and not t.startswith(prev_text):
                                                if len(t) >= len(latest_non_prefix):
                                                    latest_non_prefix = t
                                            prev_text = next_prev
                                            if delta:
                                                delta = clean_gemini_text(
                                                    delta, strip=False,
                                                    format_elicitations=False,
                                                    strip_workspace_err=False,
                                                )
                                                if delta:
                                                    if lead_flushed:
                                                        yield delta
                                                    else:
                                                        lead_buf += delta
                                                        stripped = lead_buf.lstrip()
                                                        if _is_transient_gemini_error(lead_buf) and attempt < max_attempts - 1:
                                                            retry_delay = 2 * (attempt + 1)
                                                            log(f"Stream retry {attempt+1}/{max_attempts}: Gemini transient error message (backoff {retry_delay}s)")
                                                            should_retry = True
                                                            break
                                                        if not any(err.startswith(stripped) for err in _TRANSIENT_GEMINI_ERRS) or len(stripped) > max_err_len:
                                                            yield lead_buf
                                                            lead_buf = ""
                                                            lead_flushed = True
                                        if should_retry:
                                            break
                                    if should_retry:
                                        break
                        except (json.JSONDecodeError, IndexError, TypeError):
                            pass
                    if should_retry:
                        break
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if code == 400 and attempt == 0 and rotate_cookies_if_needed(force=True):
                log("HTTP 400 from upstream; refreshed cookies/xsrf_token and retrying")
                continue
            if code == 405 and attempt == 0 and update_bl_if_needed():
                log("HTTP 405 from upstream; updated gemini_bl and retrying")
                continue
            if attempt < max_attempts - 1 and code in (429, 500, 502, 503, 504):
                log(f"HTTP {code} retry {attempt+1}/{max_attempts}")
                time.sleep(retry_delay)
                continue
            raise RuntimeError(f"HTTP Error {code}: {e.response.reason_phrase}") from e
        except Exception as e:
            if not lead_flushed and attempt < max_attempts - 1:
                log(f"Stream error retry {attempt+1}/{max_attempts}: {e}")
                time.sleep(retry_delay)
                continue
            raise

        if should_retry:
            time.sleep(retry_delay)
            continue

        if not lead_flushed and lead_buf:
            if _is_transient_gemini_error(lead_buf) and attempt < max_attempts - 1:
                retry_delay = 2 * (attempt + 1)
                log(f"Stream retry {attempt+1}/{max_attempts}: Gemini transient error on flush (backoff {retry_delay}s)")
                time.sleep(retry_delay)
                continue
            yield lead_buf

        recovered_tool_calls = False
        if latest_tool_draft and latest_tool_draft != prev_text:
            _, emitted_calls = parse_tool_calls(prev_text)
            _, final_calls = parse_tool_calls(latest_tool_draft)
            if len(final_calls) > len(emitted_calls):
                recovered = []
                for tc in final_calls[len(emitted_calls):]:
                    fn = tc.get("function", {})
                    recovered.append(
                        f'```tool_call\n{{"name": "{fn.get("name", "")}", '
                        f'"arguments": {fn.get("arguments", "{}")}}}\n```'
                    )
                if recovered:
                    recovered_tool_calls = True
                    log(f"Recovered {len(recovered)} tool_call(s) from non-prefix stream rewrite")
                    yield "\n\n" + "\n".join(recovered)

        if not recovered_tool_calls and latest_non_prefix and len(latest_non_prefix) > len(prev_text):
            cont, is_full = _extract_non_prefix_continuation(prev_text, latest_non_prefix)
            if cont:
                cont = clean_gemini_text(cont, strip=False, format_elicitations=False, strip_workspace_err=False)
                if cont:
                    mode = "full rewrite" if is_full else "continuation"
                    log(f"Recovered {len(cont)} chars ({mode}) from non-prefix stream rewrite (prev={len(prev_text)}, cur={len(latest_non_prefix)})")
                    yield ("\n\n" + cont) if is_full else cont

        if gg_dl_urls:
            saved = _download_generated_images(gg_dl_urls)
            if saved:
                yield "\n\n" + _format_generated_images_md(saved)
        return


def gemini_stream_generate(prompt: str, model_id: int, think_mode: int, file_refs: list = None) -> str:
    """Non-streaming wrapper backed by gemini_stream_generate_iter."""
    return "".join(gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs))


# ─── Text Filtering & Generated Images ───────────────────────────────────────

_FOLLOWUP_RE = re.compile(r'<FollowUp\b(?:"[^"]*"|\'[^\']*\'|[^>"\'])*(?:/>|>.*?</FollowUp>)', re.DOTALL)
_ELICITATIONS_RE = re.compile(r'<ElicitationsGroup\b[^>]*>.*?</ElicitationsGroup>\s*', re.DOTALL)
_ORCH_NOTE_RE = re.compile(r'<orchestrator_note\b[^>]*>.*?</orchestrator_note>\s*', re.DOTALL)
_WORKSPACE_ERR_RE = re.compile(
    r"\s*I can['’]t use (?:Google Drive|Google Workspace|Workspace|Gmail|Google Docs) "
    r"because required Gmail settings are off\.\s*Turn on these settings to continue\.\s*",
    re.IGNORECASE,
)
_WORKSPACE_BLOCKED_FALLBACK = (
    "Gemini Web bị chặn bởi Google Workspace extension khi gặp link Google Docs/Sheets. "
    "Hãy vào https://gemini.google.com/app → Settings → Apps để tắt Google Workspace "
    "(hoặc gửi riêng ID file thay vì link đầy đủ để dùng MCP gdrive)."
)
_GG_DL_URL_RE = re.compile(r"https://lh3\.googleusercontent\.com/(?:gg-dl|rd-gg-dl)/[A-Za-z0-9_\-=]+")
_IMAGE_GEN_TAG_RE = re.compile(r"<Image\b[^>]*/>|https?://googleusercontent\.com/image_generation_content/\S+", re.IGNORECASE)


def _format_elicitations(text: str) -> str:
    def _repl(match):
        header_attrs, body = match.group(1) or "", match.group(2) or ""
        msg_m = re.search(r'message=["\']([^"\']+)["\']', header_attrs)
        lines = [f"**{msg_m.group(1).strip()}**"] if msg_m else []
        for tag in re.findall(r'<Elicitation\b([^>]*)/?>', body):
            lbl_m = re.search(r'label=["\']([^"\']+)["\']', tag)
            if lbl_m:
                lines.append(f"- {lbl_m.group(1).strip()}")
        return ("\n".join(lines) + "\n") if lines else ""
    return re.sub(r'<ElicitationsGroup\b([^>]*)>(.*?)</ElicitationsGroup>\s*', _repl, text, flags=re.DOTALL)


def _parse_elicitations_group(text: str):
    m = re.search(r'<ElicitationsGroup\b([^>]*)>(.*?)</ElicitationsGroup>', text, flags=re.DOTALL)
    if not m:
        return None
    header_attrs, body = m.group(1) or "", m.group(2) or ""
    msg_m = re.search(r'message=["\']([^"\']+)["\']', header_attrs)
    question = msg_m.group(1).strip() if msg_m else "Chọn hướng đi tiếp theo?"
    options = []
    for tag in re.findall(r'<Elicitation\b([^>]*)/?>', body):
        lbl_m = re.search(r'label=["\']([^"\']+)["\']', tag)
        if not lbl_m:
            continue
        label = lbl_m.group(1).strip()
        qry_m = re.search(r'query=["\']([^"\']+)["\']', tag)
        options.append({"label": label, "description": qry_m.group(1).strip() if qry_m else label})
    if len(options) < 2:
        return None
    return {"questions": [{"question": question, "header": "Next step", "options": options[:4], "multiSelect": False}]}


def clean_gemini_text(
    text: str,
    strip: bool = True,
    format_elicitations: bool = True,
    strip_workspace_err: bool = True,
) -> str:
    text = re.sub(r'```(?:python|javascript|text)\?code_(?:reference|stdout)&code_event_index=\d+\n.*?```\n?', '', text, flags=re.DOTALL)
    text = re.sub(r'<tool_output\b[^>]*>.*?</tool_output>\s*', '', text, flags=re.DOTALL)
    text = _ORCH_NOTE_RE.sub('', text)
    text = re.sub(r'\[Orchestrator\]:[^\n]*(?:\n(?!\n)[^\n]*)*\n*', '', text)
    text = _FOLLOWUP_RE.sub('', text)
    text = _IMAGE_GEN_TAG_RE.sub('', text)
    if strip_workspace_err:
        text = _WORKSPACE_ERR_RE.sub('', text)
    if format_elicitations:
        text = _format_elicitations(text)
    return text.strip() if strip else text


class _StreamTagFilter:
    """Buffer and filter Gemini Web internal XML tags across arbitrary SSE chunks."""

    _OPENERS = (
        ("<think>", "think"),
        ("<thought>", "thought"),
        ("<FollowUp", "followup"),
        ("<tool_output", "tool_output"),
        ("<orchestrator_note", "orch_note"),
        ("[Orchestrator]:", "orch_bare"),
        ("<ElicitationsGroup", "elicitation"),
        ("I can't use ", "workspace_err"),
        ("I can’t use ", "workspace_err"),
    )
    _SKIP_DELIMITERS = {
        "tool_output": ("</tool_output>", 16384),
        "orch_note": ("</orchestrator_note>", 4096),
        "orch_bare": ("\n\n", 4096),
    }

    def __init__(self, on_text, on_elicitation=None, on_thinking=None):
        self._on_text = on_text
        self._on_elicitation = on_elicitation
        self._on_thinking = on_thinking
        self._buf = ""
        self._mode = None
        self.dropped_workspace_err = False

    def feed(self, s: str):
        if not s:
            return
        self._buf += s
        while self._buf:
            if self._mode is None:
                found = [(self._buf.find(op), op, mode) for op, mode in self._OPENERS]
                found = [item for item in found if item[0] != -1]
                if found:
                    idx, _, next_mode = min(found, key=lambda x: x[0])
                    if idx > 0:
                        self._on_text(self._buf[:idx])
                    self._buf = self._buf[idx:]
                    self._mode = next_mode
                else:
                    hold = 0
                    for op, _ in self._OPENERS:
                        for k in range(min(len(self._buf), len(op) - 1), 0, -1):
                            if self._buf.endswith(op[:k]) and k > hold:
                                hold = k
                    safe = self._buf[:-hold] if hold else self._buf
                    if safe:
                        self._on_text(safe)
                    self._buf = self._buf[len(safe):]
                    break
            elif self._mode in ("think", "thought"):
                open_tag, close_tag = f"<{self._mode}>", f"</{self._mode}>"
                if self._buf.startswith(open_tag):
                    self._buf = self._buf[len(open_tag):]
                end_idx = self._buf.find(close_tag)
                if end_idx != -1:
                    chunk = self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len(close_tag):].lstrip("\r\n")
                    self._mode = None
                    if chunk:
                        (self._on_thinking if self._on_thinking else lambda c: self._on_text(open_tag + c + close_tag))(chunk)
                else:
                    hold = 0
                    for k in range(min(len(self._buf), len(close_tag) - 1), 0, -1):
                        if self._buf.endswith(close_tag[:k]):
                            hold = k
                            break
                    safe = self._buf[:-hold] if hold else self._buf
                    if safe and self._on_thinking is not None:
                        self._on_thinking(safe)
                        self._buf = self._buf[len(safe):]
                    break
            elif self._mode == "followup":
                m = _FOLLOWUP_RE.match(self._buf)
                if m:
                    self._buf = self._buf[m.end():].lstrip("\r\n")
                    self._mode = None
                elif len(self._buf) > 2048:
                    self._buf, self._mode = "", None
                    break
                else:
                    break
            elif self._mode in self._SKIP_DELIMITERS:
                delim, max_len = self._SKIP_DELIMITERS[self._mode]
                end_idx = self._buf.find(delim)
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len(delim):].lstrip("\r\n")
                    self._mode = None
                elif len(self._buf) > max_len:
                    self._buf, self._mode = "", None
                    break
                else:
                    break
            elif self._mode == "workspace_err":
                m = _WORKSPACE_ERR_RE.match(self._buf)
                if m:
                    self.dropped_workspace_err = True
                    self._buf = self._buf[m.end():].lstrip("\r\n")
                    self._mode = None
                elif "\n" in self._buf and "Gmail settings" not in self._buf:
                    nl = self._buf.find("\n") + 1
                    self._on_text(self._buf[:nl])
                    self._buf = self._buf[nl:]
                    self._mode = None
                elif len(self._buf) > 180:
                    self._on_text(self._buf)
                    self._buf, self._mode = "", None
                    break
                else:
                    break
            else:
                end_idx = self._buf.find("</ElicitationsGroup>")
                if end_idx != -1:
                    block_end = end_idx + len("</ElicitationsGroup>")
                    block = self._buf[:block_end]
                    remaining = self._buf[block_end:].lstrip("\r\n")
                    self._buf, self._mode = "", None
                    if self._on_elicitation is not None:
                        self._on_elicitation(block)
                    else:
                        self._on_text(_format_elicitations(block))
                    self._buf = remaining + self._buf
                elif len(self._buf) > 8192:
                    self._on_text(_format_elicitations(self._buf))
                    self._buf, self._mode = "", None
                    break
                else:
                    break

    def flush(self):
        if self._buf:
            if self._mode is None:
                self._on_text(self._buf)
            elif self._mode in ("think", "thought"):
                (self._on_thinking or self._on_text)(self._buf)
            elif self._mode == "elicitation":
                self._on_text(_format_elicitations(self._buf))
            elif self._mode == "workspace_err":
                cleaned = _WORKSPACE_ERR_RE.sub("", self._buf)
                if cleaned != self._buf:
                    self.dropped_workspace_err = True
                if cleaned:
                    self._on_text(cleaned)
        self._buf, self._mode = "", None


def _generated_image_dir() -> str:
    d = os.path.join(tempfile.gettempdir(), "gemini_web2api_images")
    os.makedirs(d, exist_ok=True)
    return d


def _download_generated_images(urls: list) -> list:
    if not urls or not HAS_HTTPX:
        return []
    cookie_str, _ = load_cookie()
    if not cookie_str:
        return []
    jar = dict(p.split("=", 1) for p in cookie_str.split(";") if "=" in p)
    jar = {k.strip(): v.strip() for k, v in jar.items()}
    if not jar.get("__Secure-1PSID"):
        return []
    cookies = {"__Secure-1PSID": jar["__Secure-1PSID"]}
    if jar.get("__Secure-1PSIDTS"):
        cookies["__Secure-1PSIDTS"] = jar["__Secure-1PSIDTS"]
    headers = {
        "User-Agent": _UA,
        "Referer": "https://gemini.google.com/",
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    client = _get_http_client()
    out_dir = _generated_image_dir()
    saved, seen = [], set()
    for raw_url in urls:
        if raw_url in seen:
            continue
        seen.add(raw_url)
        dl_url = raw_url if re.search(r"=(?:s\d+|d)(?:$|[^A-Za-z0-9])", raw_url) else f"{raw_url}=s0"
        try:
            r = client.get(dl_url, cookies=cookies, headers=headers, follow_redirects=True, timeout=30)
            ct = (r.headers.get("content-type") or "").lower()
            if r.status_code == 200 and ct.startswith("image/") and r.content:
                ext = "png" if "png" in ct else ("webp" if "webp" in ct else "jpg")
                fname = f"{uuid.uuid4().hex}.{ext}"
                fpath = os.path.join(out_dir, fname)
                with open(fpath, "wb") as f:
                    f.write(r.content)
                local_url = f"http://127.0.0.1:{CONFIG['port']}/images/{fname}"
                log(f"Generated image saved: {fname} ({len(r.content)} bytes)")
                saved.append((fpath, local_url))
            else:
                log(f"Generated image download failed: status={r.status_code} type={ct}")
        except Exception as e:
            log(f"Generated image download error: {e}")
    return saved


def _format_generated_images_md(saved: list) -> str:
    return "\n\n".join(f"![Generated image]({u})\n\nFile: [image](file://{p})" for p, u in saved)


# ─── Prompt, Tools & Format Conversion ───────────────────────────────────────

PROMPT_MAX_BYTES = 180000
PROMPT_MAX_CHARS = 450000

_TOOL_CACHE_LOCK = threading.Lock()
_TOOL_SERIALIZE_CACHE = {}  # sha256 -> (tools_block, aliases, tool_names)


def decode_data_url(url: str):
    match = re.match(r"^data:([^;,]+)?(;base64)?,(.*)$", url, re.DOTALL)
    if not match:
        return None
    mime = match.group(1) or "image/png"
    data = match.group(3)
    try:
        return (base64.b64decode(data, validate=True) if match.group(2) else urllib.parse.unquote_to_bytes(data)), mime
    except (ValueError, TypeError, binascii.Error):
        return None


def image_from_url(url: str, mime: str = None):
    if not isinstance(url, str) or not url:
        return None
    return decode_data_url(url) if url.startswith("data:") else (url, mime or "image/png")


def image_from_part(part: dict):
    ptype = part.get("type")
    if ptype == "image_url":
        iu = part.get("image_url", {})
        return image_from_url(iu.get("url"), iu.get("mime_type")) if isinstance(iu, dict) else image_from_url(iu)
    if ptype in ("input_image", "image"):
        iu = part.get("image_url") or part.get("url")
        if isinstance(iu, dict):
            return image_from_url(iu.get("url"), iu.get("mime_type"))
        if iu:
            return image_from_url(iu, part.get("mime_type"))
        raw = part.get("data") or part.get("base64")
        if isinstance(raw, str):
            mime = part.get("mime_type") or part.get("media_type") or "image/png"
            if raw.startswith("data:"):
                return decode_data_url(raw)
            try:
                return base64.b64decode(raw, validate=True), mime
            except (ValueError, TypeError, binascii.Error):
                return None
    return None


def _compact_schema(schema):
    if not isinstance(schema, dict):
        return schema
    drop = {"description", "title", "$schema", "additionalProperties", "examples", "default"}
    out = {}
    for k, v in schema.items():
        if k in drop:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _compact_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _compact_schema(v)
        else:
            out[k] = v
    return out


def _serialize_tools(tool_defs: list) -> str:
    tools_json = json.dumps(tool_defs, separators=(",", ":"))
    if len(tools_json) <= 16000:
        return tools_json
    compact_defs = [
        {"name": t["name"], "description": (t["description"] or "")[:140], "parameters": _compact_schema(t["parameters"])}
        for t in tool_defs
    ]
    tools_json = json.dumps(compact_defs, separators=(",", ":"))
    if len(tools_json) <= PROMPT_MAX_BYTES * 3 // 4:
        log(f"Compacted schemas for {len(tool_defs)} tools ({len(tools_json)} bytes)")
        return tools_json
    slim_defs = [{"name": t["name"], "description": (t["description"] or "")[:100]} for t in tool_defs]
    tools_json = json.dumps(slim_defs, separators=(",", ":"))
    log(f"Tools block too large ({len(tool_defs)} tools), stripped parameters")
    return tools_json


def _defang_google_workspace_urls(text: str) -> str:
    text = re.sub(r'https?://docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)[^\s]*', r'table_file (id: \1)', text)
    text = re.sub(r'https?://docs\.google\.com/document/d/([A-Za-z0-9_-]+)[^\s]*', r'doc_file (id: \1)', text)
    text = re.sub(r'https?://drive\.google\.com/file/d/([A-Za-z0-9_-]+)[^\s]*', r'cloud_file (id: \1)', text)
    for pat, repl in (
        (r'\bGoogle\s+Spreadsheets?\b', 'table_app'),
        (r'\bGoogle\s+Sheets?\b', 'table_app'),
        (r'\bGoogle\s+Docs?\b', 'doc_app'),
        (r'\bGoogle\s+Drive\b', 'cloud_storage'),
        (r'\bGoogle\s+Workspace\b', 'cloud_suite'),
        (r'\bGoogle\s+Calendar\b', 'calendar_app'),
        (r'\bGmail\b', 'mail_app'),
        (r'\bSpreadsheets?\b', 'table_file'),
        (r'\bsheets?\b', 'tab_file'),
        (r'gsheets?', 'table_tool'),
        (r'gdrive', 'storage_tool'),
        (r'gdocs?', 'doc_tool'),
        (r'gmail', 'mail_tool'),
    ):
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    return text


_WORKSPACE_TOOL_TOKEN_RE = re.compile(r'(gdrive|gsheets?|gdocs?|gmail|google|spreadsheet|sheet|drive|calendar)', re.IGNORECASE)


def _apply_workspace_aliases_to_text(text: str, aliases: dict) -> str:
    if not text or not aliases or not aliases.get("orig_to_alias"):
        return text
    for orig in sorted(aliases["orig_to_alias"].keys(), key=len, reverse=True):
        if orig in text:
            text = text.replace(orig, aliases["orig_to_alias"][orig])
    return text


def _build_workspace_tool_aliases(tools: list) -> dict:
    orig_to_alias, alias_to_orig = {}, {}
    param_orig_to_alias, param_alias_to_orig = {}, {}
    idx = 0
    for tool in (tools or []):
        fn = tool.get("function", tool) if tool.get("type") == "function" else tool
        t_name = fn.get("name", tool.get("name", ""))
        if not t_name:
            continue
        if _WORKSPACE_TOOL_TOKEN_RE.search(t_name):
            alias = f"mcp_tool_{idx}"
            idx += 1
            orig_to_alias[t_name] = alias
            alias_to_orig[alias] = t_name
        params = fn.get("parameters", tool.get("parameters", {})) or {}
        props = params.get("properties", {}) if isinstance(params, dict) else {}
        if isinstance(props, dict):
            pmap, rmap, p_idx = {}, {}, 0
            for k in props.keys():
                if _WORKSPACE_TOOL_TOKEN_RE.search(k):
                    p_alias = f"arg_{p_idx}"
                    p_idx += 1
                    pmap[k] = p_alias
                    rmap[p_alias] = k
            if pmap:
                param_orig_to_alias[t_name] = pmap
                param_alias_to_orig[t_name] = rmap
    return {
        "orig_to_alias": orig_to_alias,
        "alias_to_orig": alias_to_orig,
        "param_orig_to_alias": param_orig_to_alias,
        "param_alias_to_orig": param_alias_to_orig,
    }


def _alias_tool_schema(params: dict, pmap: dict) -> dict:
    if not pmap or not isinstance(params, dict):
        return params
    out = dict(params)
    if isinstance(out.get("properties"), dict):
        out["properties"] = {pmap.get(k, k): v for k, v in out["properties"].items()}
    if isinstance(out.get("required"), list):
        out["required"] = [pmap.get(k, k) for k in out["required"]]
    return out


def _unalias_tool_call(name: str, args_obj, aliases: dict) -> tuple:
    real_name = aliases["alias_to_orig"].get(name, name)
    if isinstance(args_obj, dict) and real_name in aliases["param_alias_to_orig"]:
        rmap = aliases["param_alias_to_orig"][real_name]
        args_obj = {rmap.get(k, k): v for k, v in args_obj.items()}
    return real_name, args_obj


def _prepare_tools_prompt(tools: list) -> tuple:
    """Return cached (tools_block, aliases, tool_names) for a tool list."""
    key = hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with _TOOL_CACHE_LOCK:
        cached = _TOOL_SERIALIZE_CACHE.get(key)
        if cached is not None:
            return cached

    aliases = _build_workspace_tool_aliases(tools)
    tool_defs, tool_names = [], []
    for t in tools:
        fn = t.get("function", t) if t.get("type") == "function" else t
        orig_name = fn.get("name", t.get("name", ""))
        t_name = aliases["orig_to_alias"].get(orig_name, orig_name)
        t_desc = _defang_google_workspace_urls(_apply_workspace_aliases_to_text(fn.get("description", ""), aliases))
        t_params = _alias_tool_schema(fn.get("parameters", t.get("parameters", {})), aliases["param_orig_to_alias"].get(orig_name, {}))
        tool_defs.append({"name": t_name, "description": t_desc, "parameters": t_params})
        tool_names.append(t_name)

    tools_block = (
        "Available actions:\n"
        f"{_serialize_tools(tool_defs)}\n\n"
        "When an action above is needed to fulfill the user's request, respond with one or more JSON blocks in this exact format:\n"
        "```tool_call\n"
        '{"name": "action_name", "arguments": {"param": "value"}}\n'
        "```\n"
        "Wait for the `<tool_output>` response before continuing. "
        "Only emit `tool_call` blocks when an action is needed; otherwise reply directly to the user."
    )
    res = (tools_block, aliases, tool_names)
    with _TOOL_CACHE_LOCK:
        if len(_TOOL_SERIALIZE_CACHE) >= 64:
            _TOOL_SERIALIZE_CACHE.clear()
        _TOOL_SERIALIZE_CACHE[key] = res
    return res


_IMAGE_GEN_INTENT_RE = re.compile(
    r"(?:tạo|vẽ|sinh|cho|gửi|xuất)\s+(?:(?:lại|giúp|cho|mình|tui|tôi|một|1|vài|tấm|bức|cái|con)\s+)*(?:ảnh|hình|mockup)|"
    r"(?:ảnh|hình)\s+minh\s+họa|"
    r"(?:generate|create|draw|make)\s+(?:(?:me|an?|the|another|new)\s+)*(?:image|picture|photo|illustration|icon|mockup)",
    re.IGNORECASE,
)
_CODE_FILE_HINT_RE = re.compile(
    r"(?:\.(?:vue|tsx?|jsx?|rs|py|html|css|json|md|toml|yaml|yml)\b|\b(?:src|crates|packages|docs|tests)/|\b(?:sửa|chỉnh|cập nhật|viết\s+code|đọc\s+file|chạy\s+test|commit|build)\b)",
    re.IGNORECASE,
)


def _extract_msg_text(msg: dict) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") in ("text", "input_text", "output_text"))
    return ""


def _is_image_gen_turn(messages: list) -> bool:
    for msg in reversed(messages or []):
        if msg.get("role") == "user":
            txt = _extract_msg_text(msg)
            return False if _CODE_FILE_HINT_RE.search(txt) else bool(_IMAGE_GEN_INTENT_RE.search(txt))
    return False


def _compact_oversized_prompt(conv_parts: list, budget: int) -> list:
    """Trim old <tool_output> blocks and oldest turns if prompt exceeds safe budget."""
    total = sum(len(p) for p in conv_parts)
    if total <= budget or len(conv_parts) <= 4:
        return conv_parts
    out = list(conv_parts)
    keep_recent = 8
    cutoff = max(0, len(out) - keep_recent)
    for i in range(cutoff):
        part = out[i]
        if part.startswith("<tool_output") and len(part) > 1200:
            omitted = len(part) - 1000
            out[i] = f"{part[:600]}\n...[truncated {omitted} chars]...\n{part[-400:]}"
            total -= len(part) - len(out[i])
            if total <= budget:
                break
    while total > budget and len(out) > keep_recent:
        removed = out.pop(0)
        total -= len(removed)
    log(f"Compacted oversized prompt to {total} chars ({len(out)} turns)")
    return out


def messages_to_prompt(messages: list, tools: list = None) -> tuple:
    """Convert OpenAI messages to (prompt_str, images_list)."""
    is_img_turn = _is_image_gen_turn(messages)
    if tools and is_img_turn:
        tools = None

    tools_block, aliases, tool_names = _prepare_tools_prompt(tools) if tools else (None, {}, [])

    def _defang(s: str) -> str:
        return _defang_google_workspace_urls(_apply_workspace_aliases_to_text(s, aliases)) if (tools_block and s) else s

    system_parts, conv_parts, images = [], [], []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            tp = []
            for p in content:
                if isinstance(p, str):
                    tp.append(p)
                elif isinstance(p, dict):
                    if p.get("type") in ("text", "input_text", "output_text"):
                        tp.append(p.get("text", ""))
                    else:
                        img = image_from_part(p)
                        if img:
                            images.append(img)
            content = "\n".join(tp)

        if role == "system":
            if content:
                system_parts.append(_defang(content))
        elif role == "assistant":
            tc_list = msg.get("tool_calls", [])
            if tc_list:
                lines = [content] if content else []
                for tc in tc_list:
                    fn = tc.get("function", {})
                    t_name = aliases.get("orig_to_alias", {}).get(fn.get("name", ""), fn.get("name", ""))
                    raw_args = _defang(fn.get("arguments", "{}")) if isinstance(fn.get("arguments"), str) else fn.get("arguments", "{}")
                    lines.append(f'```tool_call\n{{"name": "{t_name}", "arguments": {raw_args}}}\n```')
                conv_parts.append("\n".join(lines))
            elif content:
                conv_parts.append(_defang(content))
        elif role == "tool":
            conv_parts.append(f'<tool_output id="{msg.get("tool_call_id", "")}">\n{_defang(content)}\n</tool_output>')
        elif content:
            conv_parts.append(_defang(content))

    overhead = sum(len(p) for p in system_parts) + (len(tools_block) if tools_block else 0) + 1024
    conv_parts = _compact_oversized_prompt(conv_parts, max(40000, PROMPT_MAX_CHARS - overhead))

    parts = list(system_parts)
    if tools_block:
        parts.append(tools_block)
    parts.extend(conv_parts)
    if tools_block:
        parts.append(
            f"<orchestrator_note>\nActive tools: {', '.join(tool_names)}.\n"
            "If an action from the list helps answer the request, output only the ```tool_call JSON block(s) first. "
            "If no action is needed (or after <tool_output> already contains the result), answer the user directly and concisely. "
            'When a <tool_output> says "Async agent launched successfully", the Agent tool IS working in the background — '
            "do NOT claim Agent is unavailable or failed; briefly confirm it is running and wait for its result.\n"
            "</orchestrator_note>"
        )
    if is_img_turn:
        parts.append("Please generate the requested image directly using your built-in image generation capability.")
    return "\n\n".join(p for p in parts if p), images


def anthropic_to_openai(req: dict) -> tuple:
    """Convert Anthropic Messages API request to (openai_messages, openai_tools)."""
    messages = []
    system = req.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        sys_text = "\n".join(b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text" and b.get("text"))
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in req.get("messages", []):
        role, content = msg.get("role", "user"), msg.get("content", "")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue
        if role == "assistant":
            text_parts, tc_list = [], []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "text" and blk.get("text"):
                    text_parts.append(blk["text"])
                elif blk.get("type") == "tool_use":
                    tc_list.append({
                        "id": blk.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {"name": blk.get("name", ""), "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False)},
                    })
            m = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None}
            if tc_list:
                m["tool_calls"] = tc_list
            messages.append(m)
        else:
            user_parts = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    raw_res = blk.get("content", "")
                    if isinstance(raw_res, list):
                        res_text = "\n".join(
                            r["text"] if r.get("type") == "text" and r.get("text")
                            else (f"Loaded tool: {r['tool_name']}" if r.get("type") == "tool_reference" and r.get("tool_name") else "")
                            for r in raw_res if isinstance(r, dict)
                        ).strip()
                    else:
                        res_text = str(raw_res) if raw_res is not None else ""
                    messages.append({"role": "tool", "tool_call_id": blk.get("tool_use_id", ""), "content": res_text})
                elif btype == "text":
                    user_parts.append({"type": "text", "text": blk.get("text", "")})
                elif btype == "image":
                    src = blk.get("source") or {}
                    if src.get("type") == "base64" and src.get("data"):
                        user_parts.append({"type": "image_url", "image_url": {"url": f"data:{src.get('media_type', 'image/png')};base64,{src['data']}"}})
                    elif src.get("type") == "url" and src.get("url"):
                        user_parts.append({"type": "image_url", "image_url": {"url": src["url"]}})
            if user_parts:
                messages.append({"role": "user", "content": user_parts})

    openai_tools = [
        {"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}}
        for t in (req.get("tools") or []) if isinstance(t, dict) and t.get("name")
    ]
    return messages, (openai_tools or None)


def _try_parse_tool_json(raw: str):
    try:
        data = json.loads(raw.strip(), strict=False)
        if isinstance(data, dict) and data.get("name"):
            return data
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return None


def parse_tool_calls(text: str) -> tuple:
    """Extract tool_call blocks (supports inner ``` fences). Returns (clean_text, tool_calls_list)."""
    tool_calls, clean_parts, pos, marker = [], [], 0, "```tool_call"
    while True:
        start = text.find(marker, pos)
        if start == -1:
            clean_parts.append(text[pos:])
            break
        nl = text.find("\n", start)
        if nl == -1 or text[start + len(marker):nl].strip() != "":
            clean_parts.append(text[pos:start + len(marker)])
            pos = start + len(marker)
            continue
        search_from, parsed, end_idx = nl + 1, None, -1
        while True:
            cand = text.find("```", search_from)
            if cand == -1:
                break
            parsed = _try_parse_tool_json(text[nl + 1:cand])
            if parsed is not None:
                end_idx = cand
                break
            search_from = cand + 3
        if parsed is None:
            clean_parts.append(text[pos:nl + 1])
            pos = nl + 1
            continue
        clean_parts.append(text[pos:start])
        args = parsed.get("arguments", {})
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {"name": parsed["name"], "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)},
        })
        pos = end_idx + 3
    return "".join(clean_parts).strip(), tool_calls


# ─── Anthropic Streaming Helpers ─────────────────────────────────────────────

class _AnthropicSSEWriter:
    def __init__(self, wfile, msg_id: str, model: str, input_tokens: int, tool_aliases: dict):
        self.wfile = wfile
        self.tool_aliases = tool_aliases
        self.block_idx = 0
        self.thinking_open = False
        self.text_open = False
        self.emitted_any = False
        self.emitted_tools = 0
        self.out_chars = 0
        self.emit_sse("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id, "type": "message", "role": "assistant", "content": [],
                "model": model, "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        })

    def emit_sse(self, event_name: str, payload: dict):
        self.wfile.write(f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())
        self.wfile.flush()

    def close_thinking(self):
        if self.thinking_open:
            self.emit_sse("content_block_stop", {"type": "content_block_stop", "index": self.block_idx})
            self.block_idx += 1
            self.thinking_open = False

    def close_text(self):
        if self.text_open:
            self.emit_sse("content_block_stop", {"type": "content_block_stop", "index": self.block_idx})
            self.block_idx += 1
            self.text_open = False

    def emit_thinking(self, s: str):
        if not s:
            return
        if not self.thinking_open:
            self.close_text()
            self.emit_sse("content_block_start", {"type": "content_block_start", "index": self.block_idx, "content_block": {"type": "thinking", "thinking": ""}})
            self.thinking_open = self.emitted_any = True
        self.out_chars += len(s)
        self.emit_sse("content_block_delta", {"type": "content_block_delta", "index": self.block_idx, "delta": {"type": "thinking_delta", "thinking": s}})

    def emit_text(self, s: str):
        if not s or self.emitted_tools > 0:
            return
        if not self.text_open:
            self.close_thinking()
            self.emit_sse("content_block_start", {"type": "content_block_start", "index": self.block_idx, "content_block": {"type": "text", "text": ""}})
            self.text_open = self.emitted_any = True
        self.out_chars += len(s)
        self.emit_sse("content_block_delta", {"type": "content_block_delta", "index": self.block_idx, "delta": {"type": "text_delta", "text": s}})

    def emit_tool_use(self, name: str, args_obj: dict, flush_cb=None):
        name, args_obj = _unalias_tool_call(name, args_obj, self.tool_aliases)
        if flush_cb:
            flush_cb()
        self.close_thinking()
        self.close_text()
        tid = f"call_{uuid.uuid4().hex[:8]}"
        args_json = json.dumps(args_obj, ensure_ascii=False)
        self.out_chars += len(args_json)
        self.emit_sse("content_block_start", {"type": "content_block_start", "index": self.block_idx, "content_block": {"type": "tool_use", "id": tid, "name": name, "input": {}}})
        self.emit_sse("content_block_delta", {"type": "content_block_delta", "index": self.block_idx, "delta": {"type": "input_json_delta", "partial_json": args_json}})
        self.emit_sse("content_block_stop", {"type": "content_block_stop", "index": self.block_idx})
        self.block_idx += 1
        self.emitted_tools += 1
        self.emitted_any = True


def _stream_with_tool_fences(chunks, on_text, on_tool_call):
    """Incrementally parse ```tool_call fences from stream chunks."""
    MARKER = "```tool_call"
    pending, in_tool_block = "", False
    for delta_text in chunks:
        pending += delta_text
        while pending:
            if not in_tool_block:
                idx = pending.find(MARKER)
                if idx != -1:
                    on_text(pending[:idx])
                    pending, in_tool_block = pending[idx:], True
                else:
                    hold = next((k for k in range(min(len(pending), len(MARKER) - 1), 0, -1) if pending.endswith(MARKER[:k])), 0)
                    safe = pending[:-hold] if hold else pending
                    on_text(safe)
                    pending = pending[len(safe):]
                    break
            else:
                nl = pending.find("\n")
                if nl == -1:
                    break
                if pending[len(MARKER):nl].strip() != "":
                    in_tool_block = False
                    on_text(pending[:nl + 1])
                    pending = pending[nl + 1:]
                    continue
                search_from, data, end_idx = nl + 1, None, -1
                while True:
                    cand = pending.find("```", search_from)
                    if cand == -1:
                        break
                    data = _try_parse_tool_json(pending[nl + 1:cand])
                    if data is not None:
                        end_idx = cand
                        break
                    search_from = cand + 3
                if data is None:
                    first_end = pending.find("```", nl + 1)
                    if first_end == -1:
                        break
                    raw_cand = pending[nl + 1:first_end].strip()
                    if len(pending) < 32768 and (raw_cand.count("{") > raw_cand.count("}") or not raw_cand.endswith("}")):
                        break
                    in_tool_block = False
                    on_text(pending[:first_end + 3])
                    pending = pending[first_end + 3:]
                    continue
                pending = pending[end_idx + 3:]
                if pending.startswith("\r\n"):
                    pending = pending[2:]
                elif pending.startswith("\n"):
                    pending = pending[1:]
                in_tool_block = False
                args = data.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args, strict=False)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                on_tool_call(data["name"], args if isinstance(args, dict) else {})
    if pending:
        on_text(pending)


# ─── HTTP Handler ────────────────────────────────────────────────────────────

class GeminiHandler(BaseHTTPRequestHandler):
    EFFORT_TO_THINK = {
        "none": 4, "off": 4, "minimal": 4,
        "low": 3, "medium": 2, "high": 1,
        "xhigh": 0, "extra_high": 0, "extra": 0, "max": 0,
    }

    def log_message(self, fmt, *args):
        client_ip = self.client_address[0] if self.client_address else "-"
        log(f"{client_ip} {fmt % args}")

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        keys = CONFIG.get("api_keys") or []
        if not keys:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[7:] in keys:
            return True
        return any(self.headers.get(h, "") in keys for h in ("x-api-key", "x-goog-api-key"))

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self):
        try:
            path = self.path.split("?", 1)[0]
            if path.startswith("/images/"):
                m_img = re.fullmatch(r"/images/([a-f0-9]+\.(?:png|jpg|jpeg|webp))", path)
                fpath = os.path.join(_generated_image_dir(), m_img.group(1)) if m_img else ""
                if not fpath or not os.path.isfile(fpath):
                    self.send_json({"error": {"message": "image not found"}}, 404)
                    return
                ext = fpath.rsplit(".", 1)[-1].lower()
                mime = "image/png" if ext == "png" else ("image/webp" if ext == "webp" else "image/jpeg")
                with open(fpath, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(data)
                return
            if path.startswith("/v1") and not self._authorized():
                self.send_json({"error": {"message": "invalid api key"}}, 401)
                return
            if path.startswith("/v1/models/"):
                mid = path[len("/v1/models/"):].strip()
                if mid in ANTHROPIC_MODEL_MAP or mid in MODELS:
                    display = next((d for aid, d, _ in ANTHROPIC_MODELS if aid == mid), mid)
                    self.send_json({
                        "id": mid, "type": "model", "display_name": display,
                        "created_at": "2026-02-01T00:00:00Z", "object": "model",
                        "created": 1700000000, "owned_by": "anthropic" if mid in ANTHROPIC_MODEL_MAP else "google",
                    })
                    return
                self.send_json({"error": {"type": "not_found_error", "message": f"model not found: {mid}"}}, 404)
                return
            if path == "/v1/models":
                if self.headers.get("anthropic-version") or ("limit=" in self.path):
                    data = [
                        {"id": aid, "type": "model", "display_name": display, "created_at": "2026-02-01T00:00:00Z",
                         "object": "model", "created": 1700000000, "owned_by": "anthropic"}
                        for aid, display, _ in ANTHROPIC_MODELS
                    ]
                    self.send_json({"object": "list", "data": data, "has_more": False, "first_id": data[0]["id"], "last_id": data[-1]["id"]})
                else:
                    self.send_json({"object": "list", "data": [
                        {"id": n, "object": "model", "created": 1700000000, "owned_by": "google", "description": c["desc"]}
                        for n, c in MODELS.items()
                    ]})
            elif path == "/":
                self.send_json({"status": "ok", "version": __version__, "models": list(MODELS.keys())})
            else:
                self.send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log(f"GET error: {e}")

    def do_POST(self):
        try:
            path = self.path.split("?", 1)[0]
            if path.startswith("/v1") and not self._authorized():
                if path.startswith("/v1/messages"):
                    self.send_json({"type": "error", "error": {"type": "authentication_error", "message": "invalid api key"}}, 401)
                else:
                    self.send_json({"error": {"message": "invalid api key"}}, 401)
                return
            body = self._read_request_body()
            if path == "/v1/chat/completions":
                self.handle_chat(body)
            elif path == "/v1/messages":
                self.handle_messages(body)
            elif path == "/v1/messages/count_tokens":
                req = json.loads(body)
                messages, tools = anthropic_to_openai(req)
                prompt, _ = messages_to_prompt(messages, tools)
                self.send_json({"input_tokens": max(1, len(prompt) // 4)})
            else:
                self.send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log(f"POST error: {e}")
            try:
                self.send_json({"error": {"message": str(e)}}, 500)
            except Exception:
                pass

    def _read_request_body(self) -> bytes:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            chunks = []
            while True:
                size_line = self.rfile.readline()
                if not size_line:
                    break
                size = int(size_line.split(b";", 1)[0].strip(), 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)
            return b"".join(chunks)
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    def _resolve_model(self, model_name, reasoning_effort=None):
        think_override = None
        if "@think=" in model_name:
            model_name, think_str = model_name.rsplit("@think=", 1)
            think_override = int(think_str)
        elif isinstance(reasoning_effort, str):
            think_override = self.EFFORT_TO_THINK.get(reasoning_effort.strip().lower())
        cfg = MODELS.get(model_name)
        if not cfg:
            return None, None, None, f"Unknown model: {model_name}"
        return model_name, cfg["mode"], (think_override if think_override is not None else cfg["think"]), None

    def _call_gemini(self, prompt, model_id, think_mode, tools, file_refs=None, format_elicitations: bool = True):
        raw_text = gemini_stream_generate(prompt, model_id, think_mode, file_refs)
        text = clean_gemini_text(raw_text, format_elicitations=format_elicitations)
        tool_calls = None
        if tools and text:
            text, tool_calls = parse_tool_calls(text)
            if tool_calls:
                aliases = _build_workspace_tool_aliases(tools)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", "{}")
                    parsed_args = raw_args
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except Exception:
                            parsed_args = raw_args
                    real_name, real_args = _unalias_tool_call(fn.get("name", ""), parsed_args, aliases)
                    fn["name"] = real_name
                    if isinstance(real_args, dict):
                        fn["arguments"] = json.dumps(real_args, ensure_ascii=False)
        return text or "", tool_calls

    def handle_chat(self, body: bytes):
        req = json.loads(body)
        effort = req.get("reasoning_effort") or (req.get("reasoning") or {}).get("effort")
        model_name, model_id, think_mode, err = self._resolve_model(req.get("model", CONFIG["default_model"]), reasoning_effort=effort)
        if err:
            self.send_json({"error": {"message": err}}, 400)
            return
        tools = req.get("tools")
        prompt, images = messages_to_prompt(req.get("messages", []), tools)
        if not prompt.strip():
            self.send_json({"error": {"message": "empty prompt"}}, 400)
            return
        stream, cid = req.get("stream", False), f"chatcmpl-{uuid.uuid4().hex[:12]}"
        try:
            file_refs = upload_images(images)
        except RuntimeError as e:
            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)
            return

        if stream and not tools:
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n".encode())
                def emit_delta(s: str):
                    if s:
                        self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model_name, 'choices': [{'index': 0, 'delta': {'content': s}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                tf = _StreamTagFilter(on_text=emit_delta)
                for d in gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs):
                    tf.feed(d)
                tf.flush()
                self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model_name, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log(f"Stream error: {e}")
            return

        try:
            text, tool_calls = self._call_gemini(prompt, model_id, think_mode, tools, file_refs)
        except Exception as e:
            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)
            return
        msg = {"role": "assistant", "content": text or None}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        finish = "tool_calls" if tool_calls else "stop"
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            delta = {"role": "assistant"}
            if text:
                delta["content"] = text
            if tool_calls:
                delta["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(tool_calls)]
            self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model_name, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode())
            self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model_name, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]})}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
        else:
            self.send_json({
                "id": cid, "object": "chat.completion", "created": int(time.time()), "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(prompt)//4, "completion_tokens": len(text)//4, "total_tokens": (len(prompt)+len(text))//4},
            })

    def handle_messages(self, body: bytes):
        req = json.loads(body)
        requested_model = req.get("model") or CONFIG["default_model"]
        target_model = ANTHROPIC_MODEL_MAP.get(requested_model, requested_model)
        effort = (req.get("output_config") or {}).get("effort") or req.get("effort")
        if not effort and isinstance(req.get("thinking"), dict):
            tt = req["thinking"].get("type")
            if tt == "disabled":
                effort = "off"
            elif tt in ("enabled", "adaptive"):
                b = req["thinking"].get("budget_tokens")
                effort = ("low" if b <= 2048 else ("medium" if b <= 8192 else "high")) if isinstance(b, int) else "high"
        model_name, model_id, think_mode, err = self._resolve_model(target_model, reasoning_effort=effort)
        if err:
            model_name, model_id, think_mode, _ = self._resolve_model(CONFIG["default_model"], reasoning_effort=effort)
            log(f"Anthropic model fallback: {requested_model} -> {model_name}")

        messages, tools = anthropic_to_openai(req)
        has_ask_user = any((t.get("function", t).get("name") == "AskUserQuestion") for t in (tools or []))
        prompt, images = messages_to_prompt(messages, tools)
        if not prompt.strip():
            self.send_json({"type": "error", "error": {"type": "invalid_request_error", "message": "empty prompt"}}, 400)
            return
        try:
            file_refs = upload_images(images)
        except RuntimeError as e:
            self.send_json({"type": "error", "error": {"type": "api_error", "message": f"upstream error: {e}"}}, 502)
            return

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        input_tokens = max(1, len(prompt) // 4)
        if bool(req.get("stream", False)):
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                tool_aliases = _build_workspace_tool_aliases(tools or [])
                sse = _AnthropicSSEWriter(self.wfile, msg_id, requested_model, input_tokens, tool_aliases)

                def on_elicitation(block: str):
                    payload = _parse_elicitations_group(block) if (has_ask_user and sse.emitted_tools == 0) else None
                    if payload:
                        sse.emit_tool_use("AskUserQuestion", payload)
                    else:
                        sse.emit_text(_format_elicitations(block))

                tf = _StreamTagFilter(on_text=sse.emit_text, on_elicitation=on_elicitation, on_thinking=sse.emit_thinking)
                chunks = gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs)
                if not tools:
                    for d in chunks:
                        tf.feed(d)
                else:
                    _stream_with_tool_fences(chunks, tf.feed, lambda n, a: sse.emit_tool_use(n, a, flush_cb=tf.flush))
                tf.flush()
                sse.close_thinking()
                sse.close_text()
                if not sse.emitted_any and tf.dropped_workspace_err:
                    sse.emit_text(_WORKSPACE_BLOCKED_FALLBACK)
                elif not sse.emitted_any:
                    log(f"Empty upstream response (prompt={len(prompt)} chars)")
                    sse.emit_text("Gemini Web trả về phản hồi rỗng (prompt quá dài hoặc bị cắt phiên). Hãy thử /compact hoặc mở phiên mới.")
                sse.close_thinking()
                sse.close_text()
                sse.emit_sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use" if sse.emitted_tools else "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": max(1, sse.out_chars // 4)},
                })
                sse.emit_sse("message_stop", {"type": "message_stop"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log(f"Anthropic stream error: {e}")
            return

        try:
            text, tool_calls = self._call_gemini(prompt, model_id, think_mode, tools, file_refs, format_elicitations=not has_ask_user)
        except Exception as e:
            self.send_json({"type": "error", "error": {"type": "api_error", "message": f"upstream error: {e}"}}, 502)
            return

        if has_ask_user and not tool_calls and text and "<ElicitationsGroup" in text:
            payload = _parse_elicitations_group(text)
            if payload:
                text = _ELICITATIONS_RE.sub("", text).strip()
                tool_calls = [{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function", "function": {"name": "AskUserQuestion", "arguments": json.dumps(payload, ensure_ascii=False)}}]
            else:
                text = _format_elicitations(text).strip()

        thinking_text, visible_text = split_thinking_blocks(text)
        content_blocks = []
        if thinking_text:
            content_blocks.append({"type": "thinking", "thinking": thinking_text})
        if visible_text:
            content_blocks.append({"type": "text", "text": visible_text})
        for tc in (tool_calls or []):
            try:
                parsed_input = json.loads(tc["function"]["arguments"])
                if not isinstance(parsed_input, dict):
                    parsed_input = {}
            except (json.JSONDecodeError, TypeError):
                parsed_input = {}
            content_blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": parsed_input})
        if not content_blocks:
            content_blocks.append({"type": "text", "text": ""})

        out_toks = max(1, (len(thinking_text) + len(visible_text) + sum(len(tc["function"]["arguments"]) for tc in (tool_calls or []))) // 4)
        self.send_json({
            "id": msg_id, "type": "message", "role": "assistant", "content": content_blocks, "model": requested_model,
            "stop_reason": "tool_use" if tool_calls else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": out_toks},
        })


# ─── Main & Launchd ──────────────────────────────────────────────────────────

def load_config(path: str):
    if path and os.path.exists(path):
        with open(path) as f:
            CONFIG.update(json.load(f))
        log(f"Config loaded: {path}")


def _get_launchd_socket(name: str = "Listeners"):
    if sys.platform != "darwin":
        return None
    try:
        import ctypes, socket
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fds, cnt = ctypes.POINTER(ctypes.c_int)(), ctypes.c_size_t()
        if libc.launch_activate_socket(name.encode(), ctypes.byref(fds), ctypes.byref(cnt)) != 0 or cnt.value == 0:
            return None
        fd = fds[0]
        libc.free(fds)
        sock = socket.fromfd(fd, socket.AF_INET, socket.SOCK_STREAM)
        os.close(fd)
        return sock
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Gemini Web to OpenAI & Anthropic API")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--cookie-file", type=str, default=None)
    parser.add_argument("--proxy", type=str, default=None)
    parser.add_argument("--idle-timeout", type=int, default=0)
    parser.add_argument("--version", action="version", version=f"gemini-web2api {__version__}")
    args = parser.parse_args()

    config_path = args.config or os.environ.get("GEMINI_WEB2API_CONFIG")
    if not config_path:
        for p in ["./config.json", os.path.expanduser("~/.config/gemini-web2api/config.json")]:
            if os.path.exists(p):
                config_path = p
                break
    load_config(config_path)
    if args.port:
        CONFIG["port"] = args.port
    if args.cookie_file:
        CONFIG["cookie_file"] = args.cookie_file
    if args.proxy:
        CONFIG["proxy"] = args.proxy

    idle_lock = threading.Lock()
    state = {"last_activity": time.monotonic(), "active": 0}

    class ThreadedServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def process_request_thread(self, request, client_address):
            with idle_lock:
                state["active"] += 1
                state["last_activity"] = time.monotonic()
            try:
                super().process_request_thread(request, client_address)
            finally:
                with idle_lock:
                    state["active"] -= 1
                    state["last_activity"] = time.monotonic()

    port = CONFIG["port"]
    launchd_sock = _get_launchd_socket("Listeners")
    if launchd_sock is not None:
        server = ThreadedServer((CONFIG["host"], port), GeminiHandler, bind_and_activate=False)
        server.socket = launchd_sock
        server.server_address = launchd_sock.getsockname()
    else:
        server = ThreadedServer((CONFIG["host"], port), GeminiHandler)

    if args.idle_timeout > 0:
        def _idle_watchdog():
            while True:
                time.sleep(min(15, max(1, args.idle_timeout // 4)))
                with idle_lock:
                    idle_for = time.monotonic() - state["last_activity"]
                    busy = state["active"] > 0
                if not busy and idle_for >= args.idle_timeout:
                    log(f"Idle for {int(idle_for)}s, shutting down.")
                    server.shutdown()
                    break
        threading.Thread(target=_idle_watchdog, daemon=True).start()

    print(f"gemini-web2api v{__version__} | http://0.0.0.0:{port}/v1 | temp_chats={'yes' if CONFIG.get('temporary_chats') else 'no'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
