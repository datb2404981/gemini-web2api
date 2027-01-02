#!/usr/bin/env python3
"""
gemini-web2api - Gemini Web to OpenAI API proxy.

Converts Google Gemini's web interface into an OpenAI-compatible API server.
Zero authentication required. Works on any platform (Windows/macOS/Linux).

Usage:
    pip install httpx
    python gemini_web2api.py [--port 8081] [--config config.json]

Client configuration (Cherry Studio, ChatBox, etc.):
    Base URL: http://localhost:8081/v1
    API Key: (anything or empty)

How it works:
    Sends requests directly to Gemini's public StreamGenerate endpoint.
    The backend does not verify authentication for basic text generation.
    Model selection via MODE_CATEGORY field [79] in the request payload.
    This is NOT a user-tier spoofing attack - the endpoint simply doesn't
    require auth for anonymous access.
"""
import json
import urllib.request
import urllib.parse
import time
import ssl
import sys
import uuid
import re
import threading
import os
import hashlib
import argparse
import base64
import binascii
from typing import Optional
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

__version__ = "1.1.0"

# ─── Configuration ───────────────────────────────────────────────────────────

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

# ─── Models ──────────────────────────────────────────────────────────────────
# Mapping from JS source: MODE_CATEGORY enum (028-6eb337387583.js)
#   1=FAST, 2=THINKING, 3=PRO, 4=AUTO, 5=FAST_DYNAMIC_THINKING, 6=FLASH_LITE

MODELS = {
    "gemini-helium": {
        "mode": 1, "think": 3,
        "desc": "Everyday help (Helium, Low thinking)",
    },
    "gemini-neon": {
        "mode": 2, "think": 1,
        "desc": "Deeper analysis (Neon, High thinking)",
    },
    "gemini-hydrogen": {
        "mode": 2, "think": 1,
        "desc": "Alias for Thinking mode (mode=2, High thinking)",
    },
    "gemini-carbon": {
        "mode": 3, "think": 1,
        "desc": "Alias for Pro / Carbon mode (mode=3, requires Carbon access)",
    },
    "gemini-4-hydrogen": {
        "mode": 3, "think": 4,
        "desc": "Alias for Pro mode (requires Pro cookie)",
    },
    "gemini-4-hydrogen-thinking": {
        "mode": 2, "think": 0,
        "desc": "Alias for Thinking mode",
    },
    "gemini-4-neon": {
        "mode": 1, "think": 4,
        "desc": "Alias for Fast mode",
    },
    "gemini-3.7-flash": {
        "mode": 1, "think": 4,
        "desc": "Latest all-around model (Gemini 3.7 Flash)",
    },
    "gemini-3.6-flash": {
        "mode": 1, "think": 4,
        "desc": "All-around model (Gemini 3.6 Flash)",
    },
    "gemini-3.5-flash": {
        "mode": 1, "think": 4,
        "desc": "Alias for gemini-3.6-flash (backend upgraded)",
    },
    "gemini-3.5-flash-thinking": {
        "mode": 2, "think": 0,
        "desc": "Deep thinking mode, longest output (~20k chars)",
    },
    "gemini-3.1-pro": {
        "mode": 3, "think": 4,
        "desc": "Pro model (requires cookie for real routing)",
    },
    "gemini-auto": {
        "mode": 4, "think": 4,
        "desc": "Auto model selection",
    },
    "gemini-3.5-flash-thinking-lite": {
        "mode": 5, "think": 0,
        "desc": "Dynamic thinking with adaptive depth",
    },
    "gemini-flash-lite": {
        "mode": 6, "think": 4,
        "desc": "Lightweight fast model",
    },
}

# ─── Utilities ───────────────────────────────────────────────────────────────

def log(msg: str):
    if CONFIG["log_requests"]:
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        sys.stderr.flush()


_COOKIE_ROTATE_LOCK = threading.Lock()
_COOKIE_ROTATE_INTERVAL_SEC = 540
_COOKIE_ROTATE_STATE = {"last_ts": 0.0, "rotating": False}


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
            k = k.strip()
            v = v.strip()
            if k and v and v.lower() != "deleted":
                jar[k] = v
                updated.append(k)
    return "; ".join(f"{k}={v}" for k, v in jar.items()), updated


def rotate_cookies_if_needed(force: bool = False) -> bool:
    """Refresh short-lived Google session cookies via RotateCookies and persist them."""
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
        # On macOS, prefer syncing fresh cookies directly from Chrome when available
        # (Google RotateCookies does not reissue __Secure-1PSIDTS).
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
        proxy = CONFIG.get("proxy")
        transport = httpx.HTTPTransport(proxy=proxy) if proxy else None
        with httpx.Client(transport=transport, timeout=15, verify=True) as client:
            resp = client.post(
                "https://accounts.google.com/RotateCookies",
                headers={
                    "Content-Type": "application/json",
                    "Cookie": cookie_str,
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                },
                content='[000,"-0000000000000000000"]',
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
    """Load cookie from file. Returns (cookie_str, sapisid)."""
    cookie_file = CONFIG.get("cookie_file")
    if not cookie_file:
        return "", None
    if not os.path.exists(cookie_file):
        return "", None
    if CONFIG.get("auto_rotate_cookies", True):
        rotate_cookies_if_needed()
    try:
        with open(cookie_file, "r") as f:
            content = f.read().strip()
        if content.startswith("{"):
            data = json.loads(content)
            cookie_str = data.get("cookie", "")
            sapisid = data.get("sapisid", "")
            # Prefer fresh xsrf_token / gemini_bl synced into the auth file over stale config.json values.
            if data.get("xsrf_token"):
                CONFIG["xsrf_token"] = data["xsrf_token"]
            if data.get("gemini_bl"):
                CONFIG["gemini_bl"] = data["gemini_bl"]
        else:
            cookie_str = content
            pairs = dict(p.split("=", 1) for p in cookie_str.split("; ") if "=" in p)
            sapisid = pairs.get("SAPISID", "")
        return cookie_str, sapisid if sapisid else None
    except Exception as e:
        log(f"Cookie load error: {e}")
        return "", None


def make_sapisidhash(sapisid: str) -> str:
    ts = int(time.time())
    h = hashlib.sha1(f"{ts} {sapisid} https://gemini.google.com".encode()).hexdigest()
    return f"SAPISIDHASH {ts}_{h}"


def account_prefix() -> str:
    """Return the Gemini account path prefix for non-default Google accounts."""
    auth_user = CONFIG.get("auth_user")
    if auth_user is None or auth_user == "":
        return ""
    return f"/u/{auth_user}"


def apply_chat_persistence_flags(inner: list) -> None:
    """Apply Gemini Web persistence flags to an outgoing request payload."""
    if CONFIG.get("temporary_chats", False):
        inner[41] = [1]
        inner[45] = 1
    else:
        inner[41] = [2]


def fetch_latest_bl() -> Optional[str]:
    """Fetch the latest gemini_bl from gemini.google.com page."""
    try:
        req = urllib.request.Request(
            "https://gemini.google.com/app",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
        ctx = ssl.create_default_context()
        proxy = CONFIG.get("proxy")
        if proxy:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy, "https": proxy}),
                urllib.request.HTTPSHandler(context=ctx))
            resp = opener.open(req, timeout=15)
        else:
            resp = urllib.request.urlopen(req, context=ctx, timeout=15)
        html = resp.read().decode("utf-8", errors="replace")
        m = re.search(r'(boq_assistant-bard-web-server_\d+\.\d+_p\d+)', html)
        if m:
            return m.group(1)
    except Exception as e:
        log(f"BL auto-update fetch failed: {e}")
    return None


def update_bl_if_needed() -> bool:
    """Attempt to fetch and update gemini_bl. Returns True if updated."""
    new_bl = fetch_latest_bl()
    if new_bl and new_bl != CONFIG["gemini_bl"]:
        log(f"BL auto-updated: {CONFIG['gemini_bl']} -> {new_bl}")
        CONFIG["gemini_bl"] = new_bl
        return True
    return False


_IMAGE_UPLOAD_CACHE = {}
_IMAGE_UPLOAD_CACHE_LOCK = threading.Lock()
_IMAGE_UPLOAD_CACHE_TTL = 43200  # 12h (Google /contrib_service/ttl_1d lives 24h)


def upload_images(images: list) -> list:
    """Upload parsed OpenAI image parts and return Gemini file references (with SHA-256 cache)."""
    if not images:
        return None
    from gemini_web2api.multimodal import detect_image_mime, fetch_image_bytes, upload_image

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
    return file_refs if file_refs else None


# ─── Gemini Protocol ─────────────────────────────────────────────────────────

_TRANSIENT_GEMINI_ERR = "I seem to be encountering an error. Can I try something else for you?"
_TRANSIENT_GEMINI_ERRS = (
    _TRANSIENT_GEMINI_ERR,
    "I'm having a hard time fulfilling your request. Can I help you with something else instead?",
)


_UPSTREAM_PACE_LOCK = threading.Lock()
_UPSTREAM_LAST_CALL_TS = 0.0
_UPSTREAM_MIN_GAP_SEC = 1.5
_BARD_THROTTLE_CODES = {"1095", "1050", "1007", "429"}


def _wait_upstream_pacing():
    """Space out upstream StreamGenerate calls to reduce Google BardErrorInfo [1095] throttling."""
    global _UPSTREAM_LAST_CALL_TS
    with _UPSTREAM_PACE_LOCK:
        now = time.monotonic()
        wait = _UPSTREAM_MIN_GAP_SEC - (now - _UPSTREAM_LAST_CALL_TS)
        if wait > 0:
            time.sleep(wait)
        _UPSTREAM_LAST_CALL_TS = time.monotonic()


def gemini_stream_generate(prompt: str, model_id: int, think_mode: int, file_refs: list = None) -> str:
    """Send prompt to Gemini StreamGenerate with retry."""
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
    inner[27] = 1
    inner[30] = [4]
    apply_chat_persistence_flags(inner)
    inner[53] = 0
    inner[59] = str(uuid.uuid4())
    inner[61] = []
    inner[68] = 1
    inner[79] = model_id

    cookie_str, sapisid = load_cookie()
    outer = [None, json.dumps(inner)]
    params = {"f.req": json.dumps(outer)}
    if CONFIG.get("xsrf_token"):
        params["at"] = CONFIG["xsrf_token"]
    body = urllib.parse.urlencode(params).encode()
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
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    if prefix:
        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])
    if cookie_str:
        headers["Cookie"] = cookie_str
    if sapisid:
        headers["Authorization"] = make_sapisidhash(sapisid)

    last_err = None
    for attempt in range(CONFIG["retry_attempts"]):
        try:
            _wait_upstream_pacing()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            ctx = ssl.create_default_context()
            proxy = CONFIG.get("proxy")
            if proxy:
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": proxy, "https": proxy}),
                    urllib.request.HTTPSHandler(context=ctx)
                )
                resp = opener.open(req, timeout=CONFIG["request_timeout_sec"])
            else:
                resp = urllib.request.urlopen(req, context=ctx, timeout=CONFIG["request_timeout_sec"])
            raw = resp.read().decode("utf-8", errors="replace")
            if "BardErrorInfo" in raw and attempt < CONFIG["retry_attempts"] - 1:
                m_err = re.search(r'BardErrorInfo"?,?\s*\[(\d+)', raw)
                if m_err and m_err.group(1) in _BARD_THROTTLE_CODES:
                    delay = 4 * (2 ** attempt)
                    log(f"Retry {attempt+1}/{CONFIG['retry_attempts']}: BardErrorInfo [{m_err.group(1)}], backoff {delay}s")
                    time.sleep(delay)
                    continue
            if (
                any(err in raw for err in _TRANSIENT_GEMINI_ERRS)
                and attempt < CONFIG["retry_attempts"] - 1
            ):
                log(f"Retry {attempt+1}/{CONFIG['retry_attempts']}: Gemini transient error message")
                time.sleep(CONFIG["retry_delay_sec"])
                continue
            return raw
        except urllib.error.HTTPError as e:
            if e.code == 405 and update_bl_if_needed():
                reqid = int(time.time()) % 1000000
                url = (
                    f"https://gemini.google.com{prefix}/_/BardChatUi/data/"
                    "assistant.lamda.BardFrontendService/StreamGenerate"
                    f"?bl={CONFIG['gemini_bl']}&hl=en&_reqid={reqid}&rt=c"
                )
                log("Retrying with updated BL...")
                last_err = e
                continue
            last_err = e
            if attempt < CONFIG["retry_attempts"] - 1:
                log(f"Retry {attempt+1}/{CONFIG['retry_attempts']}: {e}")
                time.sleep(CONFIG["retry_delay_sec"])
        except Exception as e:
            last_err = e
            if attempt < CONFIG["retry_attempts"] - 1:
                log(f"Retry {attempt+1}/{CONFIG['retry_attempts']}: {e}")
                time.sleep(CONFIG["retry_delay_sec"])
    raise last_err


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
    # Non-prefix replacement (e.g. second draft/candidate): keep prev_text
    # rather than splicing two texts together at len(prev_text).
    log(f"Stream non-prefix replacement ignored (prev={len(prev_text)} chars, cur={len(current_text)} chars)")
    return "", prev_text


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _extract_non_prefix_continuation(prev_text: str, rewritten_text: str) -> tuple[str, bool]:
    """Recover dropped text when Gemini Web rewrites an earlier prefix mid-stream.

    Returns (text_to_emit, is_full_replacement).
    """
    if not rewritten_text or len(rewritten_text) <= len(prev_text):
        return "", False
    if not prev_text:
        return rewritten_text, False

    # 1) Exact tail-anchor match: resume cleanly with zero duplication.
    tail_src = prev_text.rstrip()
    for n in (80, 48, 28, 16):
        if len(tail_src) < n:
            continue
        anchor = tail_src[-n:]
        idx = rewritten_text.find(anchor)
        if idx != -1:
            after = rewritten_text[idx + len(anchor):]
            return (after, False) if after.strip() else ("", False)

    # 2) In-place edit / broken URL on the last line: match the start of the
    #    last incomplete line so we jump straight past that line without
    #    re-emitting the entire earlier response.
    lines = prev_text.split("\n")
    last_line = lines[-1].strip()
    if len(last_line) >= 16:
        line_prefix = last_line[:min(len(last_line), 40)]
        idx = rewritten_text.find(line_prefix)
        if idx != -1:
            line_end = rewritten_text.find("\n", idx)
            if line_end != -1:
                after = rewritten_text[line_end:]
                return (after, False) if after.strip() else ("", False)

    # 3) Common-prefix guard: if rewritten_text still shares the opening with
    #    prev_text, NEVER emit a full rewrite (that duplicates everything).
    #    Resume at the next newline near len(prev_text).
    lcp = _longest_common_prefix_len(prev_text, rewritten_text)
    if lcp >= min(len(prev_text), 40) or lcp >= int(len(prev_text) * 0.5):
        next_nl = rewritten_text.find("\n", max(0, len(prev_text) - 10))
        resume = next_nl if next_nl != -1 else len(prev_text)
        after = rewritten_text[resume:]
        return (after, False) if after.strip() else ("", False)

    # 4) Completely different draft (no tail, line, or prefix match): only emit
    #    if substantially longer than what was already emitted.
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


def gemini_stream_generate_iter(prompt: str, model_id: int, think_mode: int, file_refs: list = None):
    """Send prompt and yield incremental text deltas using httpx streaming."""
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
    inner[27] = 1
    inner[30] = [4]
    apply_chat_persistence_flags(inner)
    inner[53] = 0
    inner[59] = str(uuid.uuid4())
    inner[61] = []
    inner[68] = 1
    inner[79] = model_id

    cookie_str, sapisid = load_cookie()
    outer = [None, json.dumps(inner)]
    params = {"f.req": json.dumps(outer)}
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
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }
    if prefix:
        headers["X-Goog-AuthUser"] = str(CONFIG["auth_user"])
    if cookie_str:
        headers["Cookie"] = cookie_str
    if sapisid:
        headers["Authorization"] = make_sapisidhash(sapisid)

    proxy = CONFIG.get("proxy")

    if not HAS_HTTPX:
        # Fallback: non-streaming with urllib
        raw = gemini_stream_generate(prompt, model_id, think_mode, file_refs)
        text = extract_response_text(raw)
        if text:
            yield text
        return

    max_attempts = max(1, CONFIG["retry_attempts"])
    transport = httpx.HTTPTransport(proxy=proxy) if proxy else None
    for attempt in range(max_attempts):
        prev_text = ""
        latest_tool_draft = ""
        latest_non_prefix = ""
        lead_buf = ""
        lead_flushed = False
        should_retry = False
        gg_dl_urls = []
        retry_delay = CONFIG["retry_delay_sec"]
        with httpx.Client(transport=transport, timeout=CONFIG["request_timeout_sec"], verify=True) as client:
            try:
                _wait_upstream_pacing()
                with client.stream("POST", url, content=body, headers=headers) as resp:
                    resp.raise_for_status()
                    buf = ""
                    for chunk in resp.iter_text():
                        buf += chunk
                        if "BardErrorInfo" in buf:
                            import re as _re
                            m = _re.search(r'BardErrorInfo"?,?\s*\[(\d+)', buf)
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
                                        if isinstance(part, list) and len(part) > 1 and part[1] and isinstance(part[1], list):
                                            for t in part[1]:
                                                if isinstance(t, str):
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
                                                                if any(err in lead_buf for err in _TRANSIENT_GEMINI_ERRS) and attempt < max_attempts - 1:
                                                                    log(f"Stream retry {attempt+1}/{max_attempts}: Gemini transient error message")
                                                                    should_retry = True
                                                                    break
                                                                if not any(err.startswith(stripped) for err in _TRANSIENT_GEMINI_ERRS) or len(stripped) > max(len(e) for e in _TRANSIENT_GEMINI_ERRS):
                                                                    yield lead_buf
                                                                    lead_buf = ""
                                                                    lead_flushed = True
                                            if should_retry:
                                                break
                                        if should_retry:
                                            break
                                if should_retry:
                                    break
                            except (json.JSONDecodeError, IndexError, TypeError):
                                pass
                        if should_retry:
                            break
            except Exception as e:
                if HAS_HTTPX and hasattr(e, 'response') and getattr(e.response, 'status_code', 0) == 405:
                    if update_bl_if_needed():
                        log("BL updated, falling back to non-streaming for this request")
                        raw = gemini_stream_generate(prompt, model_id, think_mode, file_refs)
                        text = extract_response_text(raw)
                        if text:
                            yield text
                        return
                raise
        if should_retry:
            time.sleep(retry_delay)
            continue
        if not lead_flushed and lead_buf:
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
                cont = clean_gemini_text(
                    cont, strip=False,
                    format_elicitations=False,
                    strip_workspace_err=False,
                )
                if cont:
                    mode = "full rewrite" if is_full else "continuation"
                    log(
                        f"Recovered {len(cont)} chars ({mode}) from non-prefix stream rewrite "
                        f"(prev={len(prev_text)}, cur={len(latest_non_prefix)})"
                    )
                    yield ("\n\n" + cont) if is_full else cont
        if gg_dl_urls:
            saved = _download_generated_images(gg_dl_urls)
            if saved:
                yield "\n\n" + _format_generated_images_md(saved)
        return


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


def _format_elicitations(text: str) -> str:
    def _repl(match):
        header_attrs = match.group(1) or ""
        body = match.group(2) or ""
        msg_m = re.search(r'message=["\']([^"\']+)["\']', header_attrs)
        lines = []
        if msg_m:
            lines.append(f"**{msg_m.group(1).strip()}**")
        for tag in re.findall(r'<Elicitation\b([^>]*)/?>', body):
            lbl_m = re.search(r'label=["\']([^"\']+)["\']', tag)
            if lbl_m:
                lines.append(f"- {lbl_m.group(1).strip()}")
        return ("\n".join(lines) + "\n") if lines else ""
    return re.sub(r'<ElicitationsGroup\b([^>]*)>(.*?)</ElicitationsGroup>\s*', _repl, text, flags=re.DOTALL)


def _parse_elicitations_group(text: str):
    """Parse <ElicitationsGroup> into Claude AskUserQuestion tool input, or None."""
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
        desc = qry_m.group(1).strip() if qry_m else label
        options.append({"label": label, "description": desc})
    if len(options) < 2:
        return None
    return {
        "questions": [{
            "question": question,
            "header": "Next step",
            "options": options[:4],
            "multiSelect": False,
        }]
    }


def clean_gemini_text(
    text: str,
    strip: bool = True,
    format_elicitations: bool = True,
    strip_workspace_err: bool = True,
) -> str:
    """Remove internal code execution artifacts."""
    text = re.sub(
        r'```(?:python|javascript|text)\?code_(?:reference|stdout)&code_event_index=\d+\n.*?```\n?',
        '', text, flags=re.DOTALL
    )
    text = re.sub(r'<tool_output\b[^>]*>.*?</tool_output>\s*', '', text, flags=re.DOTALL)
    text = _ORCH_NOTE_RE.sub('', text)
    text = re.sub(r'\[Orchestrator\]:[^\n]*(?:\n(?!\n)[^\n]*)*\n*', '', text)
    text = _FOLLOWUP_RE.sub('', text)
    text = re.sub(r'<Image\b[^>]*/>|https?://googleusercontent\.com/image_generation_content/\S+', '', text, flags=re.IGNORECASE)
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
                open_tag = f"<{self._mode}>"
                close_tag = f"</{self._mode}>"
                if self._buf.startswith(open_tag):
                    self._buf = self._buf[len(open_tag):]
                end_idx = self._buf.find(close_tag)
                if end_idx != -1:
                    chunk = self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len(close_tag):].lstrip("\r\n")
                    self._mode = None
                    if chunk:
                        if self._on_thinking is not None:
                            self._on_thinking(chunk)
                        else:
                            self._on_text(open_tag + chunk + close_tag)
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
                    self._buf = ""
                    self._mode = None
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
                    self._buf = ""
                    self._mode = None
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
                    self._buf = ""
                    self._mode = None
                    break
                else:
                    break
            else:
                end_idx = self._buf.find("</ElicitationsGroup>")
                if end_idx != -1:
                    block_end = end_idx + len("</ElicitationsGroup>")
                    block = self._buf[:block_end]
                    remaining = self._buf[block_end:].lstrip("\r\n")
                    self._buf = ""
                    self._mode = None
                    if self._on_elicitation is not None:
                        self._on_elicitation(block)
                    else:
                        self._on_text(_format_elicitations(block))
                    self._buf = remaining + self._buf
                elif len(self._buf) > 8192:
                    self._on_text(_format_elicitations(self._buf))
                    self._buf = ""
                    self._mode = None
                    break
                else:
                    break

    def flush(self):
        if self._buf:
            if self._mode is None:
                self._on_text(self._buf)
            elif self._mode in ("think", "thought"):
                if self._on_thinking is not None:
                    self._on_thinking(self._buf)
                else:
                    self._on_text(self._buf)
            elif self._mode == "elicitation":
                self._on_text(_format_elicitations(self._buf))
            elif self._mode == "workspace_err":
                cleaned = _WORKSPACE_ERR_RE.sub("", self._buf)
                if cleaned != self._buf:
                    self.dropped_workspace_err = True
                if cleaned:
                    self._on_text(cleaned)
        self._buf = ""
        self._mode = None


_GG_DL_URL_RE = re.compile(r"https://lh3\.googleusercontent\.com/(?:gg-dl|rd-gg-dl)/[A-Za-z0-9_\-=]+")
_IMAGE_GEN_TAG_RE = re.compile(r"<Image\b[^>]*/>|https?://googleusercontent\.com/image_generation_content/\S+", re.IGNORECASE)


def _generated_image_dir() -> str:
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "gemini_web2api_images")
    os.makedirs(d, exist_ok=True)
    return d


def _download_generated_images(urls: list) -> list:
    """Download Gemini Web generated images using 1PSID + 1PSIDTS cookies and return [(local_path, local_url)]."""
    if not urls or not HAS_HTTPX:
        return []
    cookie_str, _ = load_cookie()
    if not cookie_str:
        return []
    jar = {}
    for part in cookie_str.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            jar[k.strip()] = v.strip()
    if not jar.get("__Secure-1PSID"):
        return []
    cookies = {"__Secure-1PSID": jar["__Secure-1PSID"]}
    if jar.get("__Secure-1PSIDTS"):
        cookies["__Secure-1PSIDTS"] = jar["__Secure-1PSIDTS"]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Referer": "https://gemini.google.com/",
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    proxy = CONFIG.get("proxy")
    transport = httpx.HTTPTransport(proxy=proxy) if proxy else None
    out_dir = _generated_image_dir()
    saved = []
    seen = set()
    with httpx.Client(cookies=cookies, headers=headers, transport=transport, follow_redirects=True, timeout=30) as client:
        for raw_url in urls:
            if raw_url in seen:
                continue
            seen.add(raw_url)
            dl_url = raw_url if re.search(r"=(?:s\d+|d)(?:$|[^A-Za-z0-9])", raw_url) else f"{raw_url}=s0"
            try:
                r = client.get(dl_url)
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
    if not saved:
        return ""
    blocks = []
    for fpath, local_url in saved:
        blocks.append(f"![Generated image]({local_url})\n\nFile: [image](file://{fpath})")
    return "\n\n".join(blocks)


def _attach_generated_images(text: str, raw: str) -> str:
    urls = _GG_DL_URL_RE.findall(raw or "")
    if not urls:
        return text
    saved = _download_generated_images(urls)
    if not saved:
        return text
    cleaned = _IMAGE_GEN_TAG_RE.sub("", text).strip()
    md = _format_generated_images_md(saved)
    return f"{cleaned}\n\n{md}".strip() if cleaned else md


def extract_response_text(raw: str, format_elicitations: bool = True) -> str:
    """Parse StreamGenerate response to extract final text."""
    import re as _re
    bard_err = _re.search(r'BardErrorInfo"?,?\s*\[(\d+)', raw)
    if bard_err:
        raise RuntimeError(f"Gemini upstream rejected request: BardErrorInfo [{bard_err.group(1)}]")
    texts = []
    for line in raw.split("\n"):
        if '"wrb.fr"' not in line or len(line) < 200:
            continue
        try:
            arr = json.loads(line)
            inner_str = arr[0][2]
            if not inner_str or len(inner_str) < 50:
                continue
            inner = json.loads(inner_str)
            if isinstance(inner, list) and len(inner) > 4 and inner[4]:
                for part in inner[4]:
                    if isinstance(part, list) and len(part) > 1 and part[1]:
                        if isinstance(part[1], list):
                            for t in part[1]:
                                if isinstance(t, str) and len(t) > 0:
                                    texts.append(t)
        except (json.JSONDecodeError, IndexError, TypeError):
            pass
    text = ""
    for t in reversed(texts):
        if t.strip():
            text = t
            break
    cleaned = clean_gemini_text(text, format_elicitations=format_elicitations)
    if "googleusercontent.com/" in raw:
        cleaned = _attach_generated_images(cleaned, raw)
    return cleaned


# ─── OpenAI Format Helpers ───────────────────────────────────────────────────

PROMPT_MAX_BYTES = 180000


def decode_data_url(url: str):
    match = re.match(r"^data:([^;,]+)?(;base64)?,(.*)$", url, re.DOTALL)
    if not match:
        return None
    mime = match.group(1) or "image/png"
    is_base64 = bool(match.group(2))
    data = match.group(3)
    try:
        if is_base64:
            return base64.b64decode(data, validate=True), mime
        return urllib.parse.unquote_to_bytes(data), mime
    except (ValueError, TypeError, binascii.Error):
        return None


def image_from_url(url: str, mime: str = None):
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:"):
        return decode_data_url(url)
    return url, mime or "image/png"


def image_from_part(part: dict):
    part_type = part.get("type")
    if part_type == "image_url":
        image_url = part.get("image_url", {})
        if isinstance(image_url, dict):
            return image_from_url(image_url.get("url"), image_url.get("mime_type"))
        return image_from_url(image_url)
    if part_type in ("input_image", "image"):
        image_url = part.get("image_url") or part.get("url")
        if isinstance(image_url, dict):
            return image_from_url(image_url.get("url"), image_url.get("mime_type"))
        if image_url:
            return image_from_url(image_url, part.get("mime_type"))
        image_data = part.get("data") or part.get("base64")
        if isinstance(image_data, str):
            mime = part.get("mime_type") or part.get("media_type") or "image/png"
            if image_data.startswith("data:"):
                return decode_data_url(image_data)
            try:
                return base64.b64decode(image_data, validate=True), mime
            except (ValueError, TypeError, binascii.Error):
                return None
    return None


def _compact_schema(schema):
    """Strip verbose metadata from JSON schema while preserving parameter names and types."""
    if not isinstance(schema, dict):
        return schema
    drop_keys = {"description", "title", "$schema", "additionalProperties", "examples", "default"}
    out = {}
    for k, v in schema.items():
        if k in drop_keys:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _compact_schema(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _compact_schema(v)
        else:
            out[k] = v
    return out


def _serialize_tools(tool_defs: list) -> str:
    """Serialize tool definitions, compacting schemas before ever dropping parameters."""
    tools_json = json.dumps(tool_defs, separators=(",", ":"))
    if len(tools_json) <= 16000:
        return tools_json

    compact_defs = [
        {
            "name": t["name"],
            "description": (t["description"] or "")[:140],
            "parameters": _compact_schema(t["parameters"]),
        }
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
    """Replace Google Docs/Sheets/Drive URLs and trigger phrases so Gemini Web's Workspace extension doesn't hijack tool turns."""
    text = re.sub(r'https?://docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)[^\s]*', r'table_file (id: \1)', text)
    text = re.sub(r'https?://docs\.google\.com/document/d/([A-Za-z0-9_-]+)[^\s]*', r'doc_file (id: \1)', text)
    text = re.sub(r'https?://drive\.google\.com/file/d/([A-Za-z0-9_-]+)[^\s]*', r'cloud_file (id: \1)', text)
    text = re.sub(r'\bGoogle\s+Spreadsheets?\b', 'table_app', text, flags=re.IGNORECASE)
    text = re.sub(r'\bGoogle\s+Sheets?\b', 'table_app', text, flags=re.IGNORECASE)
    text = re.sub(r'\bGoogle\s+Docs?\b', 'doc_app', text, flags=re.IGNORECASE)
    text = re.sub(r'\bGoogle\s+Drive\b', 'cloud_storage', text, flags=re.IGNORECASE)
    text = re.sub(r'\bGoogle\s+Workspace\b', 'cloud_suite', text, flags=re.IGNORECASE)
    text = re.sub(r'\bGoogle\s+Calendar\b', 'calendar_app', text, flags=re.IGNORECASE)
    text = re.sub(r'\bGmail\b', 'mail_app', text, flags=re.IGNORECASE)
    text = re.sub(r'\bSpreadsheets?\b', 'table_file', text, flags=re.IGNORECASE)
    text = re.sub(r'\bsheets?\b', 'tab_file', text, flags=re.IGNORECASE)
    text = re.sub(r'gsheets?', 'table_tool', text, flags=re.IGNORECASE)
    text = re.sub(r'gdrive', 'storage_tool', text, flags=re.IGNORECASE)
    text = re.sub(r'gdocs?', 'doc_tool', text, flags=re.IGNORECASE)
    text = re.sub(r'gmail', 'mail_tool', text, flags=re.IGNORECASE)
    return text


def _apply_workspace_aliases_to_text(text: str, aliases: dict) -> str:
    """Replace original Workspace tool names with their neutral aliases in prose/tool outputs."""
    if not text or not aliases or not aliases.get("orig_to_alias"):
        return text
    for orig in sorted(aliases["orig_to_alias"].keys(), key=len, reverse=True):
        alias = aliases["orig_to_alias"][orig]
        if orig in text:
            text = text.replace(orig, alias)
    return text


_WORKSPACE_TOOL_TOKEN_RE = re.compile(
    r'(gdrive|gsheets?|gdocs?|gmail|google|spreadsheet|sheet|drive|calendar)',
    re.IGNORECASE,
)


def _build_workspace_tool_aliases(tools: list) -> dict:
    """Map Workspace-named tools and parameters to neutral aliases and back."""
    orig_to_alias = {}
    alias_to_orig = {}
    param_orig_to_alias = {}
    param_alias_to_orig = {}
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
            pmap = {}
            rmap = {}
            p_idx = 0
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
    """Rename Workspace-triggering parameter keys in a tool JSON schema."""
    if not pmap or not isinstance(params, dict):
        return params
    out = dict(params)
    props = out.get("properties")
    if isinstance(props, dict):
        out["properties"] = {pmap.get(k, k): v for k, v in props.items()}
    req = out.get("required")
    if isinstance(req, list):
        out["required"] = [pmap.get(k, k) for k in req]
    return out


def _unalias_tool_call(name: str, args_obj, aliases: dict) -> tuple:
    """Restore original tool name and parameter keys from neutral aliases."""
    real_name = aliases["alias_to_orig"].get(name, name)
    if isinstance(args_obj, dict) and real_name in aliases["param_alias_to_orig"]:
        rmap = aliases["param_alias_to_orig"][real_name]
        args_obj = {rmap.get(k, k): v for k, v in args_obj.items()}
    return real_name, args_obj


_IMAGE_GEN_INTENT_RE = re.compile(
    r"(?:tạo|vẽ|sinh|cho|gửi|xuất)\s+(?:(?:lại|giúp|cho|mình|tui|tôi|một|1|vài|tấm|bức|cái|con)\s+)*(?:ảnh|hình|mockup)|"
    r"(?:ảnh|hình)\s+minh\s+họa|"
    r"(?:generate|create|draw|make)\s+(?:(?:me|an?|the|another|new)\s+)*(?:image|picture|photo|illustration|icon|mockup)",
    re.IGNORECASE,
)


_CODE_FILE_HINT_RE = re.compile(
    r"(?:\.(?:vue|tsx?|jsx?|rs|py|html|css|json|md|toml|yaml|yml)\b|"
    r"\b(?:src|crates|packages|docs|tests)/|"
    r"\b(?:sửa|chỉnh|cập nhật|viết\s+code|đọc\s+file|chạy\s+test|commit|build)\b)",
    re.IGNORECASE,
)


def _is_image_gen_turn(messages: list) -> bool:
    """Return True only when the latest user turn is a pure image-generation request."""
    for msg in reversed(messages or []):
        if msg.get("role") == "user":
            txt = _extract_msg_text(msg)
            if _CODE_FILE_HINT_RE.search(txt):
                return False
            return bool(_IMAGE_GEN_INTENT_RE.search(txt))
    return False


def _extract_msg_text(msg: dict) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            c.get("text", "") for c in content
            if isinstance(c, dict) and c.get("type") in ("text", "input_text", "output_text")
        )
    return ""


def messages_to_prompt(messages: list, tools: list = None) -> tuple:
    """Convert OpenAI messages to (prompt_str, images_list)."""
    is_img_turn = _is_image_gen_turn(messages)
    if tools and is_img_turn:
        tools = None
    system_parts = []
    conv_parts = []
    images = []
    tools_block = None
    tool_names = []
    aliases = _build_workspace_tool_aliases(tools or [])
    if tools:
        tool_defs = []
        for tool in tools:
            fn = tool.get("function", tool) if tool.get("type") == "function" else tool
            t_name = fn.get("name", tool.get("name", ""))
            out_name = aliases["orig_to_alias"].get(t_name, t_name)
            if out_name:
                tool_names.append(out_name)
            raw_params = fn.get("parameters", tool.get("parameters", {}))
            out_params = _alias_tool_schema(raw_params, aliases["param_orig_to_alias"].get(t_name, {}))
            tool_defs.append({
                "name": out_name,
                "description": fn.get("description", tool.get("description", "")),
                "parameters": out_params,
            })
        if tool_defs:
            tools_json = _defang_google_workspace_urls(_serialize_tools(tool_defs))
            tools_block = (
                "You are helping choose and execute the next API call from the available actions below.\n"
                "When an action is needed, reply with a fenced Markdown code block labeled `tool_call` "
                "containing valid JSON: {\"name\": \"...\", \"arguments\": {...}}.\n"
                "Example:\n"
                '```tool_call\n{"name": "func_name", "arguments": {"param": "value"}}\n```\n\n'
                f"Available actions:\n{tools_json}"
            )
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for c in content:
                if c.get("type") in ("text", "input_text", "output_text"):
                    text_parts.append(c.get("text", ""))
                else:
                    image = image_from_part(c)
                    if image:
                        images.append(image)
                        text_parts.append("[Image attached]")
            content = " ".join(text_parts)
        if role == "system":
            if content:
                sys_val = _defang_google_workspace_urls(_apply_workspace_aliases_to_text(content, aliases)) if tools_block else content
                system_parts.append(f"[System instruction]: {sys_val}")
        elif role == "assistant":
            if msg.get("tool_calls"):
                tc_strs = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    orig_name = fn.get("name") or ""
                    out_name = aliases["orig_to_alias"].get(orig_name, orig_name)
                    raw_args = fn.get("arguments", "{}")
                    pmap = aliases["param_orig_to_alias"].get(orig_name)
                    if pmap and isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                            if isinstance(parsed_args, dict):
                                raw_args = json.dumps({pmap.get(k, k): v for k, v in parsed_args.items()}, ensure_ascii=False)
                        except Exception:
                            pass
                    raw_args = _defang_google_workspace_urls(_apply_workspace_aliases_to_text(raw_args, aliases)) if (tools_block and isinstance(raw_args, str)) else raw_args
                    tc_strs.append(
                        f'```tool_call\n{{"name": "{out_name}", '
                        f'"arguments": {raw_args}}}\n```'
                    )
                conv_parts.append(f"[Assistant]: {content or ''}\n" + "\n".join(tc_strs))
            else:
                text_val = _defang_google_workspace_urls(_apply_workspace_aliases_to_text(content, aliases)) if (tools_block and content) else content
                conv_parts.append(f"[Assistant]: {text_val}")
        elif role == "tool":
            tool_label = msg.get("name") or msg.get("tool_call_id") or "tool"
            tool_val = _defang_google_workspace_urls(_apply_workspace_aliases_to_text(content, aliases)) if (tools_block and content) else content
            conv_parts.append(f'<tool_output id="{tool_label}">\n{tool_val}\n</tool_output>')
        else:
            if content:
                conv_parts.append(_defang_google_workspace_urls(_apply_workspace_aliases_to_text(content, aliases)) if tools_block else content)
    parts = list(system_parts)
    if tools_block:
        parts.append(tools_block)
    parts.extend(conv_parts)
    if tools_block:
        names_preview = ", ".join(tool_names)
        parts.append(
            f"<orchestrator_note>\n"
            f"Active tools: {names_preview}.\n"
            "If an action from the list helps answer the request, output only the ```tool_call JSON block(s) first. "
            "If no action is needed (or after <tool_output> already contains the result), answer the user directly and concisely. "
            'When a <tool_output> says "Async agent launched successfully", the Agent tool IS working in the background — '
            "do NOT claim Agent is unavailable or failed; briefly confirm it is running and wait for its result.\n"
            "</orchestrator_note>"
        )
    if is_img_turn:
        parts.append(
            "Please generate the requested image directly using your built-in image generation capability."
        )
    return "\n\n".join(p for p in parts if p), images


def google_contents_to_prompt(req: dict) -> tuple:
    """Convert Google API contents to (prompt_str, images_list)."""
    parts = []
    images = []

    sys_inst = req.get("systemInstruction")
    if sys_inst:
        sys_text = " ".join(
            part.get("text", "") for part in sys_inst.get("parts", []) if part.get("text")
        )
        if sys_text:
            parts.append(f"[System instruction]: {sys_text}")

    for content in req.get("contents", []):
        role = content.get("role", "user")
        text_parts = []
        for part in content.get("parts", []):
            if part.get("text"):
                text_parts.append(part["text"])
            elif part.get("inlineData"):
                data = part["inlineData"]
                try:
                    images.append((
                        base64.b64decode(data["data"], validate=True),
                        data.get("mimeType", "image/png"),
                    ))
                    text_parts.append("[Image attached]")
                except (KeyError, ValueError, TypeError, binascii.Error):
                    pass
        text = " ".join(text_parts)
        if role == "model":
            parts.append(f"[Assistant]: {text}")
        else:
            parts.append(text)

    return "\n\n".join(part for part in parts if part), images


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


def anthropic_to_openai(req: dict) -> tuple:
    """Convert Anthropic Messages API request to (openai_messages, openai_tools)."""
    messages = []

    system = req.get("system")
    if isinstance(system, str) and system:
        messages.append({"role": "system", "content": system})
    elif isinstance(system, list):
        sys_text = "\n".join(
            blk.get("text", "") for blk in system
            if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text")
        )
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in req.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        if role == "assistant":
            text_parts = []
            tc_list = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text" and blk.get("text"):
                    text_parts.append(blk["text"])
                elif btype == "tool_use":
                    tc_list.append({
                        "id": blk.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": blk.get("name", ""),
                            "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                        },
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
                        res_parts = []
                        for r in raw_res:
                            if not isinstance(r, dict):
                                continue
                            if r.get("type") == "text" and r.get("text"):
                                res_parts.append(r["text"])
                            elif r.get("type") == "tool_reference" and r.get("tool_name"):
                                res_parts.append(f"Loaded tool: {r['tool_name']}")
                        res_text = "\n".join(res_parts)
                    else:
                        res_text = str(raw_res) if raw_res is not None else ""
                    messages.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id", ""),
                        "content": res_text,
                    })
                elif btype == "text":
                    user_parts.append({"type": "text", "text": blk.get("text", "")})
                elif btype == "image":
                    src = blk.get("source") or {}
                    if src.get("type") == "base64" and src.get("data"):
                        mt = src.get("media_type", "image/png")
                        user_parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mt};base64,{src['data']}"},
                        })
                    elif src.get("type") == "url" and src.get("url"):
                        user_parts.append({
                            "type": "image_url",
                            "image_url": {"url": src["url"]},
                        })
            if user_parts:
                messages.append({"role": "user", "content": user_parts})

    openai_tools = []
    for t in req.get("tools") or []:
        if isinstance(t, dict) and t.get("name"):
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            })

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
    tool_calls = []
    clean_parts = []
    pos = 0
    marker = "```tool_call"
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
        search_from = nl + 1
        parsed = None
        end_idx = -1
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
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": parsed["name"],
                "arguments": args_str,
            },
        })
        pos = end_idx + 3
    clean = "".join(clean_parts).strip()
    return clean, tool_calls


# ─── HTTP Handler ────────────────────────────────────────────────────────────

class GeminiHandler(BaseHTTPRequestHandler):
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
        # Authorization: Bearer <key>
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[7:] in keys:
            return True
        # header keys (OpenAI x-api-key / Google x-goog-api-key)
        for h in ("x-api-key", "x-goog-api-key"):
            if self.headers.get(h, "") in keys:
                return True
        # query param ?key= (Gemini CLI native style)
        if "?" in self.path:
            for pair in self.path.split("?", 1)[1].split("&"):
                if pair.startswith("key=") and pair[4:] in keys:
                    return True
        return False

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
                if not m_img:
                    self.send_json({"error": {"message": "invalid image path"}}, 404)
                    return
                fpath = os.path.join(_generated_image_dir(), m_img.group(1))
                if not os.path.isfile(fpath):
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
                        "id": mid,
                        "type": "model",
                        "display_name": display,
                        "created_at": "2026-02-01T00:00:00Z",
                        "object": "model",
                        "created": 1700000000,
                        "owned_by": "anthropic" if mid in ANTHROPIC_MODEL_MAP else "google",
                    })
                    return
                self.send_json({"error": {"type": "not_found_error", "message": f"model not found: {mid}"}}, 404)
                return
            if path == "/v1/models":
                is_anthropic = bool(self.headers.get("anthropic-version")) or ("limit=" in self.path)
                if is_anthropic:
                    data = [
                        {
                            "id": aid,
                            "type": "model",
                            "display_name": display,
                            "created_at": "2026-02-01T00:00:00Z",
                            "object": "model",
                            "created": 1700000000,
                            "owned_by": "anthropic",
                        }
                        for aid, display, _ in ANTHROPIC_MODELS
                    ]
                    self.send_json({
                        "object": "list",
                        "data": data,
                        "has_more": False,
                        "first_id": data[0]["id"],
                        "last_id": data[-1]["id"],
                    })
                else:
                    self.send_json({"object": "list", "data": [
                        {"id": n, "object": "model", "created": 1700000000,
                         "owned_by": "google", "description": c["desc"]}
                        for n, c in MODELS.items()
                    ]})
            elif path.startswith("/v1beta/models"):
                self._handle_google_models_list()
            elif path == "/":
                self.send_json({"status": "ok", "version": __version__,
                                "models": list(MODELS.keys())})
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
                    self.send_json({
                        "type": "error",
                        "error": {"type": "authentication_error", "message": "invalid api key"},
                    }, 401)
                else:
                    self.send_json({"error": {"message": "invalid api key"}}, 401)
                return
            body = self._read_request_body()
            if path == "/v1/chat/completions":
                self.handle_chat(body)
            elif path == "/v1/responses":
                self.handle_responses(body)
            elif path == "/v1/messages":
                self.handle_messages(body)
            elif path == "/v1/messages/count_tokens":
                self.handle_messages_count_tokens(body)
            elif ":streamGenerateContent" in path:
                self._handle_google_generate(body, stream=True)
            elif ":generateContent" in path:
                self._handle_google_generate(body, stream=False)
            else:
                self.send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log(f"POST error: {e}")
            try:
                self.send_json({"error": {"message": str(e)}}, 500)
            except:
                pass

    def _read_request_body(self) -> bytes:
        transfer_encoding = self.headers.get("Transfer-Encoding", "")
        if "chunked" in transfer_encoding.lower():
            chunks = []
            while True:
                size_line = self.rfile.readline()
                if not size_line:
                    break
                size_text = size_line.split(b";", 1)[0].strip()
                try:
                    size = int(size_text, 16)
                except ValueError:
                    raise ValueError("invalid chunked request body")
                if size == 0:
                    while True:
                        trailer = self.rfile.readline()
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.read(2)
            return b"".join(chunks)

        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    EFFORT_TO_THINK = {
        "none": 4, "off": 4, "minimal": 4,
        "low": 3, "medium": 2, "high": 1,
        "xhigh": 0, "extra_high": 0, "extra": 0, "max": 0,
    }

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
        raw = gemini_stream_generate(prompt, model_id, think_mode, file_refs)
        text = extract_response_text(raw, format_elicitations=format_elicitations)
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
        model_name, model_id, think_mode, err = self._resolve_model(
            req.get("model", CONFIG["default_model"]), reasoning_effort=effort)
        if err:
            self.send_json({"error": {"message": err}}, 400)
            return

        tools = req.get("tools")
        prompt, images = messages_to_prompt(req.get("messages", []), tools)
        if not prompt.strip():
            self.send_json({"error": {"message": "empty prompt"}}, 400)
            return

        stream = req.get("stream", False)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        try:
            file_refs = upload_images(images)
        except RuntimeError as e:
            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)
            return

        if stream and not tools:
            # True streaming: forward chunks as they arrive
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                first_chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                               "model": model_name, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(first_chunk)}\n\n".encode())
                def emit_openai_delta(s: str):
                    if not s:
                        return
                    chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                             "model": model_name, "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()

                tag_filter = _StreamTagFilter(on_text=emit_openai_delta)
                for delta_text in gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs):
                    tag_filter.feed(delta_text)
                tag_filter.flush()
                # Final chunk
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                         "model": model_name, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log(f"Stream error: {e}")
            return

        # Non-streaming (or tool calling which needs full response)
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
            # Stream mode with tools: send OpenAI-compatible SSE chunks (with index on delta.tool_calls)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            delta = {"role": "assistant"}
            if text:
                delta["content"] = text
            if tool_calls:
                delta["tool_calls"] = [
                    {"index": idx, **tc} for idx, tc in enumerate(tool_calls)
                ]
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                     "model": model_name, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            done_chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                          "model": model_name, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
            self.wfile.write(f"data: {json.dumps(done_chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self.send_json({
                "id": cid, "object": "chat.completion", "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(prompt)//4, "completion_tokens": len(text)//4,
                          "total_tokens": (len(prompt)+len(text))//4},
            })

    def handle_responses(self, body: bytes):
        """OpenAI Responses API for Codex CLI compatibility."""
        req = json.loads(body)
        effort = req.get("reasoning_effort") or (req.get("reasoning") or {}).get("effort")
        model_name, model_id, think_mode, err = self._resolve_model(
            req.get("model", CONFIG["default_model"]), reasoning_effort=effort)
        if err:
            self.send_json({"error": {"message": err}}, 400)
            return

        input_items = req.get("input", [])
        tools = req.get("tools")

        messages = []
        if req.get("instructions"):
            messages.append({"role": "system", "content": req["instructions"]})
        if isinstance(input_items, str):
            messages.append({"role": "user", "content": input_items})
        elif isinstance(input_items, list):
            for item in input_items:
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif isinstance(item, dict):
                    if item.get("type") == "function_call_output":
                        messages.append({"role": "tool", "tool_call_id": item.get("call_id", ""),
                                         "name": item.get("name", ""), "content": item.get("output", "")})
                    elif item.get("type") in ("input_text", "input_image", "image"):
                        messages.append({"role": "user", "content": [item]})
                    elif item.get("role") == "assistant" or (item.get("type") == "message" and item.get("role") == "assistant"):
                        cp = item.get("content", [])
                        text_acc, tc_list = "", []
                        if isinstance(cp, list):
                            for c in cp:
                                if isinstance(c, dict):
                                    if c.get("type") == "output_text": text_acc += c.get("text", "")
                                    elif c.get("type") == "function_call": tc_list.append(c)
                        elif isinstance(cp, str):
                            text_acc = cp
                        m = {"role": "assistant", "content": text_acc or None}
                        if tc_list:
                            m["tool_calls"] = [{"id": tc.get("call_id", f"call_{i}"), "type": "function",
                                                "function": {"name": tc.get("name",""), "arguments": tc.get("arguments","{}")}}
                                               for i, tc in enumerate(tc_list)]
                        messages.append(m)
                    else:
                        role = item.get("role", "user")
                        messages.append({"role": role, "content": item.get("content", "")})

        if tools:
            tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("parameters", {})}}
                     if t.get("type") == "function" and "function" not in t else t for t in tools]

        prompt, images = messages_to_prompt(messages, tools)
        if not prompt.strip():
            self.send_json({"error": {"message": "empty input"}}, 400)
            return

        try:
            file_refs = upload_images(images)
            text, tool_calls = self._call_gemini(prompt, model_id, think_mode, tools, file_refs)
        except Exception as e:
            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)
            return

        rid = f"resp_{uuid.uuid4().hex[:16]}"
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        output = []
        if tool_calls:
            for tc in tool_calls:
                output.append({"type": "function_call", "id": tc["id"], "call_id": tc["id"],
                               "name": tc["function"]["name"], "arguments": tc["function"]["arguments"], "status": "completed"})
        if text or not tool_calls:
            output.append({"type": "message", "id": mid, "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": text or "", "annotations": []}]})

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            seq = [0]

            def emit(ev_type, **fields):
                seq[0] += 1
                ev = {"type": ev_type, "sequence_number": seq[0], **fields}
                self.wfile.write(f"event: {ev_type}\ndata: {json.dumps(ev)}\n\n".encode())

            usage = {"input_tokens": len(prompt)//4, "output_tokens": len(text)//4, "total_tokens": (len(prompt)+len(text))//4}
            base_resp = {"id": rid, "object": "response", "created_at": int(time.time()), "model": model_name}
            emit("response.created", response={**base_resp, "status": "in_progress", "output": [], "usage": None})
            emit("response.in_progress", response={**base_resp, "status": "in_progress", "output": [], "usage": None})
            for oi, item in enumerate(output):
                if item["type"] == "function_call":
                    pending = {"type": "function_call", "id": item["id"], "call_id": item["call_id"],
                               "name": item["name"], "arguments": "", "status": "in_progress"}
                    emit("response.output_item.added", output_index=oi, item=pending)
                    emit("response.function_call_arguments.delta", item_id=item["id"], output_index=oi, delta=item["arguments"])
                    emit("response.function_call_arguments.done", item_id=item["id"], output_index=oi, arguments=item["arguments"])
                    emit("response.output_item.done", output_index=oi, item=item)
                elif item["type"] == "message":
                    pending = {"type": "message", "id": item["id"], "role": "assistant", "status": "in_progress", "content": []}
                    emit("response.output_item.added", output_index=oi, item=pending)
                    for ci, cp in enumerate(item["content"]):
                        emit("response.content_part.added", item_id=item["id"], output_index=oi, content_index=ci,
                             part={"type": "output_text", "text": "", "annotations": []})
                        emit("response.output_text.delta", item_id=item["id"], output_index=oi, content_index=ci, delta=cp["text"])
                        emit("response.output_text.done", item_id=item["id"], output_index=oi, content_index=ci, text=cp["text"])
                        emit("response.content_part.done", item_id=item["id"], output_index=oi, content_index=ci, part=cp)
                    emit("response.output_item.done", output_index=oi, item=item)
            emit("response.completed", response={**base_resp, "status": "completed", "output": output, "usage": usage})
            self.wfile.flush()
        else:
            self.send_json({"id": rid, "object": "response", "created_at": int(time.time()), "status": "completed",
                            "model": model_name, "output": output,
                            "usage": {"input_tokens": len(prompt)//4, "output_tokens": len(text)//4, "total_tokens": (len(prompt)+len(text))//4}})

    # ─── Anthropic Messages API ──────────────────────────────────────────────

    def _send_anthropic_error(self, err_type: str, message: str, status: int):
        self.send_json({"type": "error", "error": {"type": err_type, "message": message}}, status)

    def handle_messages_count_tokens(self, body: bytes):
        req = json.loads(body)
        messages, tools = anthropic_to_openai(req)
        prompt, _ = messages_to_prompt(messages, tools)
        self.send_json({"input_tokens": max(1, len(prompt) // 4)})

    def handle_messages(self, body: bytes):
        """Anthropic Messages API (/v1/messages) with SSE streaming and tool support."""
        req = json.loads(body)
        requested_model = req.get("model") or CONFIG["default_model"]
        target_model = ANTHROPIC_MODEL_MAP.get(requested_model, requested_model)
        effort = (req.get("output_config") or {}).get("effort") or req.get("effort")
        if not effort and isinstance(req.get("thinking"), dict):
            t_type = req["thinking"].get("type")
            if t_type == "disabled":
                effort = "off"
            elif t_type in ("enabled", "adaptive"):
                budget = req["thinking"].get("budget_tokens")
                if isinstance(budget, int):
                    effort = "low" if budget <= 2048 else ("medium" if budget <= 8192 else "high")
                else:
                    effort = "high"
        model_name, model_id, think_mode, err = self._resolve_model(target_model, reasoning_effort=effort)
        if err:
            model_name, model_id, think_mode, _ = self._resolve_model(CONFIG["default_model"], reasoning_effort=effort)
            log(f"Anthropic model fallback: {requested_model} -> {model_name}")

        messages, tools = anthropic_to_openai(req)
        has_ask_user_question = any(
            (t.get("function", t).get("name") == "AskUserQuestion")
            for t in (tools or [])
        )
        prompt, images = messages_to_prompt(messages, tools)
        if not prompt.strip():
            self._send_anthropic_error("invalid_request_error", "empty prompt", 400)
            return

        try:
            file_refs = upload_images(images)
        except RuntimeError as e:
            self._send_anthropic_error("api_error", f"upstream error: {e}", 502)
            return

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        input_tokens = max(1, len(prompt) // 4)
        stream = bool(req.get("stream", False))

        def emit_sse(event_name: str, payload: dict):
            self.wfile.write(
                f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
            )
            self.wfile.flush()

        def start_sse():
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            emit_sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": requested_model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            })

        if stream:
            try:
                start_sse()
                block_idx = 0
                thinking_block_open = False
                text_block_open = False
                emitted_any = False
                emitted_tools = 0
                out_chars = 0

                def ensure_thinking_open():
                    nonlocal thinking_block_open, emitted_any
                    if not thinking_block_open:
                        close_text_if_open()
                        emit_sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {"type": "thinking", "thinking": ""},
                        })
                        thinking_block_open = True
                        emitted_any = True

                def close_thinking_if_open():
                    nonlocal thinking_block_open, block_idx
                    if thinking_block_open:
                        emit_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        block_idx += 1
                        thinking_block_open = False

                def ensure_text_open():
                    nonlocal text_block_open, emitted_any
                    if not text_block_open:
                        close_thinking_if_open()
                        emit_sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {"type": "text", "text": ""},
                        })
                        text_block_open = True
                        emitted_any = True

                def close_text_if_open():
                    nonlocal text_block_open, block_idx
                    if text_block_open:
                        emit_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        block_idx += 1
                        text_block_open = False

                def emit_thinking(s: str):
                    nonlocal out_chars
                    if not s:
                        return
                    ensure_thinking_open()
                    out_chars += len(s)
                    emit_sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "thinking_delta", "thinking": s},
                    })

                def emit_raw_text(s: str):
                    nonlocal out_chars
                    if not s or emitted_tools > 0:
                        return
                    ensure_text_open()
                    out_chars += len(s)
                    emit_sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {"type": "text_delta", "text": s},
                    })

                def handle_elicitation(block: str):
                    payload = _parse_elicitations_group(block) if (has_ask_user_question and emitted_tools == 0) else None
                    if payload:
                        emit_tool_use("AskUserQuestion", payload)
                    else:
                        emit_raw_text(_format_elicitations(block))

                tag_filter = _StreamTagFilter(
                    on_text=emit_raw_text,
                    on_elicitation=handle_elicitation,
                    on_thinking=emit_thinking,
                )
                emit_text = tag_filter.feed
                flush_followup = tag_filter.flush

                tool_aliases = _build_workspace_tool_aliases(tools or [])

                def emit_tool_use(name: str, args_obj: dict):
                    nonlocal block_idx, emitted_tools, emitted_any, out_chars
                    name, args_obj = _unalias_tool_call(name, args_obj, tool_aliases)
                    flush_followup()
                    close_thinking_if_open()
                    close_text_if_open()
                    tid = f"call_{uuid.uuid4().hex[:8]}"
                    args_json = json.dumps(args_obj, ensure_ascii=False)
                    out_chars += len(args_json)
                    emit_sse("content_block_start", {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tid,
                            "name": name,
                            "input": {},
                        },
                    })
                    emit_sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": args_json,
                        },
                    })
                    emit_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    block_idx += 1
                    emitted_tools += 1
                    emitted_any = True

                if not tools:
                    for delta_text in gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs):
                        emit_text(delta_text)
                else:
                    MARKER = "```tool_call"
                    pending = ""
                    in_tool_block = False
                    for delta_text in gemini_stream_generate_iter(prompt, model_id, think_mode, file_refs):
                        pending += delta_text
                        while pending:
                            if not in_tool_block:
                                idx = pending.find(MARKER)
                                if idx != -1:
                                    emit_text(pending[:idx])
                                    pending = pending[idx:]
                                    in_tool_block = True
                                else:
                                    hold = 0
                                    for k in range(min(len(pending), len(MARKER) - 1), 0, -1):
                                        if pending.endswith(MARKER[:k]):
                                            hold = k
                                            break
                                    safe = pending[:-hold] if hold else pending
                                    emit_text(safe)
                                    pending = pending[len(safe):]
                                    break
                            else:
                                nl = pending.find("\n")
                                if nl == -1:
                                    break
                                if pending[len(MARKER):nl].strip() != "":
                                    in_tool_block = False
                                    emit_text(pending[:nl + 1])
                                    pending = pending[nl + 1:]
                                    continue
                                search_from = nl + 1
                                data = None
                                end_idx = -1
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
                                    emit_text(pending[:first_end + 3])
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
                                if not isinstance(args, dict):
                                    args = {}
                                emit_tool_use(data["name"], args)
                    if pending:
                        emit_text(pending)

                flush_followup()
                close_thinking_if_open()
                close_text_if_open()
                if not emitted_any and tag_filter.dropped_workspace_err:
                    emit_raw_text(_WORKSPACE_BLOCKED_FALLBACK)
                if not emitted_any:
                    ensure_text_open()
                    flush_followup()
                close_thinking_if_open()
                close_text_if_open()
                stop_reason = "tool_use" if emitted_tools else "end_turn"
                emit_sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": max(1, out_chars // 4)},
                })
                emit_sse("message_stop", {"type": "message_stop"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log(f"Anthropic stream error: {e}")
            return

        try:
            text, tool_calls = self._call_gemini(
                prompt, model_id, think_mode, tools, file_refs,
                format_elicitations=not has_ask_user_question,
            )
        except Exception as e:
            self._send_anthropic_error("api_error", f"upstream error: {e}", 502)
            return

        if has_ask_user_question and not tool_calls and text and "<ElicitationsGroup" in text:
            payload = _parse_elicitations_group(text)
            if payload:
                text = _ELICITATIONS_RE.sub("", text).strip()
                tool_calls = [{
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": "AskUserQuestion",
                        "arguments": json.dumps(payload, ensure_ascii=False),
                    },
                }]
            else:
                text = _format_elicitations(text).strip()

        thinking_text, visible_text = split_thinking_blocks(text)
        content_blocks = []
        if thinking_text:
            content_blocks.append({"type": "thinking", "thinking": thinking_text})
        if visible_text:
            content_blocks.append({"type": "text", "text": visible_text})
        if tool_calls:
            for tc in tool_calls:
                try:
                    parsed_input = json.loads(tc["function"]["arguments"])
                    if not isinstance(parsed_input, dict):
                        parsed_input = {}
                except (json.JSONDecodeError, TypeError):
                    parsed_input = {}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "input": parsed_input,
                })
        if not content_blocks:
            content_blocks.append({"type": "text", "text": ""})

        stop_reason = "tool_use" if tool_calls else "end_turn"
        output_tokens = max(
            1,
            (len(thinking_text) + len(visible_text) + sum(len(tc["function"]["arguments"]) for tc in (tool_calls or []))) // 4,
        )

        self.send_json({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": content_blocks,
            "model": requested_model,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        })


    # ─── Google Native API (Gemini CLI compatible) ────────────────────────────

    def _parse_google_model_from_path(self):
        """Extract model name from /v1beta/models/{model}:method path."""
        m = re.match(r'/v1beta/models/([^:?]+)', self.path)
        if m:
            return m.group(1)
        return None

    def _handle_google_models_list(self):
        """GET /v1beta/models — Google AI format model list."""
        models = []
        for name, cfg in MODELS.items():
            models.append({
                "name": f"models/{name}",
                "displayName": name,
                "description": cfg["desc"],
                "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
            })
        self.send_json({"models": models})

    def _handle_google_generate(self, body: bytes, stream: bool):
        """Handle Google native generateContent / streamGenerateContent."""
        req = json.loads(body)
        model_name = self._parse_google_model_from_path()
        if not model_name:
            self.send_json({"error": {"message": "model not specified in path"}}, 400)
            return

        model_name, model_id, think_mode, err = self._resolve_model(model_name)
        if err:
            self.send_json({"error": {"message": err}}, 400)
            return

        prompt, images = google_contents_to_prompt(req)
        if not prompt.strip():
            self.send_json({"error": {"message": "empty content"}}, 400)
            return

        try:
            file_refs = upload_images(images)
            text, _ = self._call_gemini(prompt, model_id, think_mode, None, file_refs)
        except Exception as e:
            self.send_json({"error": {"message": f"upstream error: {e}"}}, 502)
            return

        candidate = {
            "content": {"parts": [{"text": text or ""}], "role": "model"},
            "finishReason": "STOP",
            "index": 0,
        }
        usage = {
            "promptTokenCount": len(prompt) // 4,
            "candidatesTokenCount": len(text) // 4,
            "totalTokenCount": (len(prompt) + len(text)) // 4,
        }
        response_obj = {
            "candidates": [candidate],
            "usageMetadata": usage,
            "modelVersion": model_name,
        }

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(response_obj)}\n\n".encode())
            self.wfile.flush()
        else:
            self.send_json(response_obj)


# ─── Main ────────────────────────────────────────────────────────────────────

def load_config(path: str):
    if path and os.path.exists(path):
        with open(path) as f:
            CONFIG.update(json.load(f))
        log(f"Config loaded: {path}")


def _get_launchd_socket(name: str = "Listeners"):
    """Return a listening socket passed by macOS launchd, or None."""
    if sys.platform != "darwin":
        return None
    try:
        import ctypes, socket
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fds = ctypes.POINTER(ctypes.c_int)()
        cnt = ctypes.c_size_t()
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
    parser = argparse.ArgumentParser(description="Gemini Web to OpenAI API")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--cookie-file", type=str, default=None, help="Path to cookie file")
    parser.add_argument("--proxy", type=str, default=None, help="HTTP proxy, e.g. http://127.0.0.1:7890")
    parser.add_argument("--idle-timeout", type=int, default=0, help="Auto-exit after N idle seconds (0=disabled)")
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

    new_bl = fetch_latest_bl()
    if new_bl:
        CONFIG["gemini_bl"] = new_bl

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

    print(f"gemini-web2api v{__version__}")
    print(f"  Listening: http://0.0.0.0:{port}")
    print(f"  Base URL:  http://localhost:{port}/v1")
    print(f"  Models:    {', '.join(MODELS.keys())}")
    print(f"  Cookie:    {'yes (' + CONFIG['cookie_file'] + ')' if CONFIG.get('cookie_file') else 'none (anonymous)'}")
    print(f"  Proxy:     {CONFIG.get('proxy') or 'none (uses system env HTTP_PROXY/HTTPS_PROXY)'}")
    print(f"  Retry:     {CONFIG['retry_attempts']}x / {CONFIG['retry_delay_sec']}s")
    print(f"  BL:        {CONFIG['gemini_bl']}")
    print(f"  Temporary: {'yes' if CONFIG.get('temporary_chats', False) else 'no'}")
    print()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.shutdown()


if __name__ == "__main__":
    main()
