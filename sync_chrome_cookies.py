#!/usr/bin/env python3
"""Sync fresh gemini.google.com cookies from Google Chrome (macOS) into gemini-auth.json."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile

CHROME_COOKIES_PATH = os.path.expanduser(
    "~/Library/Application Support/Google/Chrome/Default/Cookies"
)
AUTH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemini-auth.json")
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _get_chrome_key_hex() -> str:
    pw = subprocess.check_output(
        ["security", "find-generic-password", "-w", "-s", "Chrome Safe Storage", "-a", "Chrome"],
        stderr=subprocess.DEVNULL,
    ).strip()
    return hashlib.pbkdf2_hmac("sha1", pw, b"saltysalt", 1003, dklen=16).hex()


def _decrypt_cookie(enc: bytes, key_hex: str) -> str:
    if not enc:
        return ""
    if not enc.startswith((b"v10", b"v11")):
        return enc.decode("utf-8", errors="ignore")
    iv_hex = (b" " * 16).hex()
    proc = subprocess.run(
        ["openssl", "enc", "-aes-128-cbc", "-d", "-K", key_hex, "-iv", iv_hex],
        input=enc[3:],
        capture_output=True,
    )
    if proc.returncode != 0:
        return ""
    out = proc.stdout
    if len(out) > 32:
        try:
            tail = out[32:].decode("utf-8")
            if all(32 <= ord(c) < 127 for c in tail):
                return tail
        except UnicodeDecodeError:
            pass
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return ""


def sync_from_chrome(auth_file: str = AUTH_FILE) -> bool:
    """Read Chrome's Cookies SQLite DB (read-only copy) and update auth_file."""
    if sys.platform != "darwin":
        print("sync_chrome_cookies: macOS only", file=sys.stderr)
        return False
    if not os.path.isfile(CHROME_COOKIES_PATH):
        print(f"sync_chrome_cookies: Chrome Cookies not found at {CHROME_COOKIES_PATH}", file=sys.stderr)
        return False

    key_hex = _get_chrome_key_hex()
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as tf:
        tmp_db = tf.name
    try:
        shutil.copy2(CHROME_COOKIES_PATH, tmp_db)
        con = sqlite3.connect(tmp_db)
        rows = con.execute(
            "SELECT host_key, name, value, encrypted_value FROM cookies "
            "WHERE host_key IN ('.google.com', 'gemini.google.com', 'www.google.com')"
        ).fetchall()
        con.close()
    finally:
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)

    jar = {}
    for host, name, val, enc in rows:
        dec = val if val else _decrypt_cookie(enc, key_hex)
        if dec and (name not in jar or host == "gemini.google.com"):
            jar[name] = dec

    if not jar.get("SID") or not jar.get("HSID") or not jar.get("APISID"):
        print("sync_chrome_cookies: missing SID/HSID/APISID in Chrome cookies", file=sys.stderr)
        return False

    data = {}
    if os.path.isfile(auth_file):
        try:
            with open(auth_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    data["cookie"] = "; ".join(f"{k}={v}" for k, v in jar.items())
    if jar.get("SAPISID"):
        data["sapisid"] = jar["SAPISID"]

    # Try refreshing xsrf_token + gemini_bl from GET /app (no secret values printed).
    has_snlm0e = False
    account_hint = None
    try:
        import httpx
        r = httpx.get(
            "https://gemini.google.com/app",
            headers={"Cookie": data["cookie"], "User-Agent": UA},
            follow_redirects=True,
            timeout=20,
        )
        m_xsrf = re.search(r'"SNlM0e":"([^"]+)"', r.text)
        if m_xsrf:
            data["xsrf_token"] = m_xsrf.group(1)
            has_snlm0e = True
        m_bl = re.search(r"boq_gemini-web-uiserver_[0-9._p]+", r.text)
        if m_bl:
            data["gemini_bl"] = m_bl.group(0)
        m_email = re.findall(r'"oPEP7c":"([^"]+)"', r.text)
        if m_email:
            e = m_email[0]
            account_hint = f"{e[:3]}***@{e.split('@')[-1]}" if "@" in e else "***"
    except Exception as e:
        print(f"sync_chrome_cookies: GET /app check failed: {e}", file=sys.stderr)

    with open(auth_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    try:
        os.chmod(auth_file, 0o600)
    except OSError:
        pass

    print(
        f"Synced {len(jar)} cookies from Chrome | "
        f"has_SNlM0e={has_snlm0e} | account={account_hint or 'none'}"
    )
    return True


if __name__ == "__main__":
    raise SystemExit(0 if sync_from_chrome() else 1)
