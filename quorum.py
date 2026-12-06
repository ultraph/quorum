#!/usr/bin/env python3
"""quorum — ask a panel of LLMs one question and get a judge's synthesis.

Pick which models sit on the panel and who judges (checkboxes or flags).
Each model can be reached two ways, per your config:

  auth = "api"  → official API with your key   (Anthropic / OpenAI / Gemini / DeepSeek)
  auth = "cli"  → your local CLI login         (claude -p / codex exec)

Zero third-party dependencies — standard library only. HTTP via urllib,
checkboxes via curses (with a plain numbered fallback when curses is absent).

Config: ~/.config/quorum/config.toml  (see config.example.toml)
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import connections
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_PATH = Path(os.environ.get(
    "QUORUM_CONFIG", Path.home() / ".config" / "quorum" / "config.toml"))

_TTY = sys.stdout.isatty()
def _c(code: str) -> str:
    return code if _TTY else ""
BOLD, DIM, RED, GRN, YEL, CYA, RST = (
    _c("\033[1m"), _c("\033[2m"), _c("\033[31m"), _c("\033[32m"),
    _c("\033[33m"), _c("\033[36m"), _c("\033[0m"))


def render_md(text: str) -> str:
    """Render Markdown to ANSI for the terminal so model answers don't show raw
    `**` / `#` markup. On non-TTY output (a pipe, a redirect, or --save) the text
    is returned unchanged, keeping piped/saved Markdown clean."""
    if not _TTY:
        return text
    b, _b = "\033[1m", "\033[22m"      # bold on / off
    i, _i = "\033[3m", "\033[23m"      # italic on / off
    cy, _cy = "\033[36m", "\033[39m"   # inline code: cyan / default fg
    dim, rst = "\033[2m", "\033[0m"

    def inline(t: str) -> str:
        codes: list[str] = []
        def stash(m: "re.Match") -> str:
            codes.append(m.group(1)); return f"\0{len(codes) - 1}\0"
        t = re.sub(r"`([^`]+)`", stash, t)                       # protect code spans
        t = re.sub(r"\*\*([^*]+)\*\*", lambda m: f"{b}{m.group(1)}{_b}", t)
        t = re.sub(r"__([^_]+)__", lambda m: f"{b}{m.group(1)}{_b}", t)
        t = re.sub(r"(^|[^*])\*([^*\n]+)\*", lambda m: f"{m.group(1)}{i}{m.group(2)}{_i}", t)
        t = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
                   lambda m: f"{m.group(1)} {dim}({m.group(2)}){rst}", t)
        return re.sub(r"\0(\d+)\0", lambda m: f"{cy}{codes[int(m.group(1))]}{_cy}", t)

    out, in_code = [], False
    for ln in text.replace("\r\n", "\n").split("\n"):
        if re.match(r"^\s*```\w*\s*$", ln):
            in_code = not in_code; continue
        if in_code:
            out.append(f"{dim}    {ln}{rst}"); continue
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            out.append(f"{b}{inline(m.group(2))}{_b}"); continue
        if re.match(r"^\s*([-*_])\1\1+\s*$", ln):
            out.append(f"{dim}{'─' * 40}{rst}"); continue
        m = re.match(r"^\s*>\s?(.*)$", ln)
        if m:
            out.append(f"{dim}│{rst} {inline(m.group(1))}"); continue
        m = re.match(r"^(\s*)[-*+]\s+(.*)$", ln)
        if m:
            out.append(f"{m.group(1)}  • {inline(m.group(2))}"); continue
        m = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", ln)
        if m:
            out.append(f"{m.group(1)}  {m.group(2)}. {inline(m.group(3))}"); continue
        out.append(inline(ln))
    return "\n".join(out)


# --- model definitions ------------------------------------------------------

@dataclass
class Model:
    name: str                # short label shown to the user
    provider: str            # anthropic | openai | xai | gemini | deepseek
    model: str               # provider model id
    auth: str = "api"        # api | cli
    api_key: str = ""        # resolved key (api mode)
    cli_bin: str = ""        # binary name/path (cli mode)
    enabled: bool = True
    subscription: str = ""   # user-declared plan label; not an auth-status check
    # result:
    answer: str = ""
    error: str = ""
    seconds: float = 0.0
    tokens_in: int = 0       # prompt tokens (exact, from API usage)
    tokens_out: int = 0      # completion tokens
    tokens_est: bool = False # True when counts are a char-based estimate (CLI)
    cost_usd: float | None = None  # exact billed cost when the provider reports it (xAI)
    # Billing details beyond plain in/out tokens: server-side tool calls and
    # cache tokens, so a run can be reconciled against the provider console.
    searches: dict = field(default_factory=dict)
    served_model: str = ""   # model id the API says actually answered


@dataclass
class Config:
    panel: list[Model] = field(default_factory=list)
    judge: Model | None = None
    judge_enabled: bool = True


# Standard API list prices, USD per 1M input/output tokens.  CLI calls use
# subscription auth, so these are deliberately estimates of API-equivalent
# spend, not an invoice.  `default` is the entitlement-aware Codex selection
# currently resolving to GPT-5.6 Terra for this account.
_API_PRICE_ESTIMATES: dict[tuple[str, str], tuple[str, float, float]] = {
    ("anthropic", "claude-opus-5-5"): ("Claude Opus 5.5", 4.00, 20.00),
    ("anthropic", "claude-haiku-5-5"): ("Claude Haiku 5.5", 0.10, 0.50),
    ("openai", "default"): ("GPT-5.6 Terra (Codex default)", 2.00, 12.00),
    ("openai", "gpt-5.6-terra"): ("GPT-5.6 Terra", 2.00, 12.00),
    ("openai", "gpt-6.1-sol"): ("GPT-6.1 Sol", 2.00, 10.00),
    # 06.12.2026: по агрегаторам цен, официальной страницей не подтверждено.
    ("openai", "gpt-6.2-sol"): ("GPT-6.2 Sol", 2.00, 10.00),
    ("xai", "grok-4.7"): ("Grok 4.7", 2.00, 6.00),
    ("xai", "grok-4.3"): ("Grok 4.3", 1.25, 2.50),
    # Peak rate (off-peak is half): an upper estimate, KB api-price-compare 20.11.2026.
    ("deepseek", "deepseek-v4-pro"): ("DeepSeek V4 Pro", 1.32, 3.96),
    # 06.12.2026, api-docs.deepseek.com pricing (peak); the web tools are not billed
    # separately since 18.11.2026 (results count as input tokens).
    ("deepseek", "deepseek-flash"): ("DeepSeek V4.1 Flash", 0.30, 1.20),
    ("deepseek", "deepseek-v4-flash"): ("DeepSeek V4.1 Flash", 0.30, 1.20),
}


def api_price_estimate(m: Model) -> dict | None:
    """Return transparent API-equivalent pricing for UI budget estimates."""
    item = _API_PRICE_ESTIMATES.get((m.provider, m.model))
    if item is None:
        return None
    label, input_per_m, output_per_m = item
    return {"label": label, "input_per_m": input_per_m, "output_per_m": output_per_m}


def estimated_api_cost(m: Model) -> float | None:
    if m.cost_usd is not None:
        return m.cost_usd
    price = api_price_estimate(m)
    if price is None or not (m.tokens_in or m.tokens_out):
        return None
    return ((m.tokens_in * price["input_per_m"]) +
            (m.tokens_out * price["output_per_m"])) / 1_000_000


def _resolve_key(raw: str) -> str:
    """Support "env:VAR" (read env), otherwise literal."""
    if raw.startswith("env:"):
        return os.environ.get(raw[4:], "")
    return raw


def _model_from_table(t: dict) -> Model:
    return Model(
        name=t["name"], provider=t["provider"], model=t["model"],
        auth=t.get("auth", "api"),
        api_key=_resolve_key(t.get("api_key", "")),
        cli_bin=t.get("cli_bin", ""),
        enabled=t.get("enabled", True),
        subscription=t.get("subscription", ""),
    )


# --- TOML loading -----------------------------------------------------------
# Python 3.11+ ships tomllib. On older interpreters (e.g. Ubuntu 22.04 / Mint 21
# = Python 3.10) it's absent, so fall back to a tiny reader that handles the flat
# subset quorum writes and documents. Keeps the "stdlib only, zero deps" promise.

try:
    import tomllib  # Python 3.11+

    def _load_toml(f) -> dict:
        return tomllib.load(f)
except ModuleNotFoundError:
    def _load_toml(f) -> dict:
        return _mini_toml(f.read().decode("utf-8"))


def _strip_inline_comment(s: str) -> str:
    """Drop a trailing `# comment`, but not a `#` inside a quoted string."""
    out, quote, esc = [], "", False
    for ch in s:
        if esc:                       # previous char was a backslash (basic str)
            out.append(ch); esc = False; continue
        if quote == '"' and ch == "\\":
            out.append(ch); esc = True; continue
        if quote:
            out.append(ch)
            if ch == quote:
                quote = ""
        elif ch in ('"', "'"):
            quote = ch; out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out).strip()


def _mini_value(s: str, lineno: int):
    s = _strip_inline_comment(s)
    if not s:
        raise ValueError(f"line {lineno}: empty value")
    if s[0] == '"':                   # basic string — JSON escapes match TOML's
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            raise ValueError(f"line {lineno}: bad string: {s!r}")
    if s[0] == "'":                   # literal string — no escapes
        if len(s) < 2 or s[-1] != "'":
            raise ValueError(f"line {lineno}: unterminated string: {s!r}")
        return s[1:-1]
    if s == "true":
        return True
    if s == "false":
        return False
    try:
        return int(s)
    except ValueError:
        raise ValueError(f"line {lineno}: cannot parse value: {s!r}")


def _mini_toml(text: str) -> dict:
    """Minimal TOML reader for quorum's own flat config shape.

    Supports exactly what quorum writes/documents: [table], [[array.of.tables]],
    key = "string" | 'literal' | true | false | int, full-line and inline `#`
    comments, and blank lines. Not a general TOML parser — used only as a
    fallback when stdlib tomllib is unavailable (Python < 3.11).
    """
    root: dict = {}
    cur: dict = root
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[[") and line.endswith("]]"):
            key = line[2:-2].strip()
            arr = root.setdefault(key, [])
            if not isinstance(arr, list):
                raise ValueError(f"line {lineno}: {key!r} is not an array of tables")
            cur = {}
            arr.append(cur)
        elif line.startswith("[") and line.endswith("]"):
            key = line[1:-1].strip()
            tbl = root.setdefault(key, {})
            if not isinstance(tbl, dict):
                raise ValueError(f"line {lineno}: {key!r} is not a table")
            cur = tbl
        elif "=" in line:
            k, _, v = line.partition("=")
            cur[k.strip()] = _mini_value(v, lineno)
        else:
            raise ValueError(f"line {lineno}: expected 'key = value', got {line!r}")
    return root


def load_config() -> Config:
    if not CONFIG_PATH.exists():
        sys.exit(f"{RED}No config:{RST} {CONFIG_PATH}\n"
                 f"Copy config.example.toml there and fill it in.")
    with open(CONFIG_PATH, "rb") as f:
        raw = _load_toml(f)
    panel = [_model_from_table(t) for t in raw.get("panel", [])]
    overrides = connections.read(CONFIG_PATH)
    for m in panel:
        override = overrides.get(m.provider, {})
        if m.provider in ("anthropic", "openai", "xai"):
            m.auth = override.get("auth", m.auth)
            m.api_key = override.get("api_key", m.api_key)
        elif m.provider == "gemini" and override.get("auth") in ("cli", "manual"):
            # Web choice: Google subscription via `agy`, or manual paste.
            m.auth = override["auth"]
            if m.auth == "cli":
                m.model = override.get("model") or AGY_MODEL
    jt = raw.get("judge", {})
    judge_enabled = jt.get("enabled", True)
    judge = None
    if "use" in jt:  # reuse a panelist by name
        judge = next((m for m in panel if m.name == jt["use"]), None)
        if judge is None:
            sys.exit(f"{RED}judge.use = '{jt['use']}' matches no panelist.{RST}")
    elif "provider" in jt:  # inline judge definition
        judge = _model_from_table({**jt, "name": jt.get("name", "judge")})
    return Config(panel=panel, judge=judge, judge_enabled=judge_enabled)


# --- providers --------------------------------------------------------------

def _http_json(url: str, payload: dict, headers: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# Claude API prices per 1M tokens: (prompt-size tier, input, output, cache read,
# 5-minute cache write). Haiku 5.5 bills the whole request at the higher tier
# once its prompt exceeds 100K tokens. Web search is $10 per 1,000; fetch is free.
_ANTHROPIC_PRICES = {
    "claude-opus-5-5": [(None, 4.00, 20.00, 0.20, 5.00)],
    "claude-haiku-5-5": [(100_000, 0.10, 0.50, 0.01, 0.125), (None, 0.50, 2.50, 0.05, 0.625)],
}
_WEB_SEARCH_USD = 0.01


def _anthropic_request_cost(model: str, u: dict) -> float | None:
    tiers = _ANTHROPIC_PRICES.get(model)
    if not tiers:
        return None
    read = int(u.get("cache_read_input_tokens") or 0)
    write = int(u.get("cache_creation_input_tokens") or 0)
    prompt = int(u.get("input_tokens") or 0) + read + write
    _, inp, out, cread, cwrite = next(tier for tier in tiers if tier[0] is None or prompt <= tier[0])
    searches = int((u.get("server_tool_use") or {}).get("web_search_requests") or 0)
    return (int(u.get("input_tokens") or 0) * inp + int(u.get("output_tokens") or 0) * out
            + read * cread + write * cwrite) / 1_000_000 + searches * _WEB_SEARCH_USD


def _api_anthropic(m: Model, prompt: str, web_tools: bool = False) -> str:
    if not m.api_key:
        raise RuntimeError("no API key (set api_key, e.g. env:ANTHROPIC_API_KEY)")
    haiku = "haiku" in m.model
    # Current Claude models always think and thinking shares max_tokens, so keep
    # headroom.
    payload = {"model": m.model, "max_tokens": 16000,
               "messages": [{"role": "user", "content": prompt}]}
    if web_tools:
        # Tool loops re-read the growing conversation (every fetched page) on
        # each step, so cache it. A one-shot prompt is never read back: caching
        # it would only add the 1.25x write premium (measured 18.10.2026).
        payload["cache_control"] = {"type": "ephemeral"}
    headers = {"x-api-key": m.api_key, "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    if not haiku:
        # fallbacks="default": a safety-classifier decline is retried server-side
        # on the model Anthropic recommends; Haiku 5.5 has no such fallback.
        payload["fallbacks"] = "default"
        headers["anthropic-beta"] = "server-side-fallback-2026-07-01"
    if web_tools:
        # Haiku only has the basic web tools (no dynamic filtering). It is the
        # cheap source reader, so cap how far it wanders.
        payload["tools"] = [
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
            {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 12},
        ] if haiku else [
            {"type": "web_search_20260209", "name": "web_search"},
            {"type": "web_fetch_20260209", "name": "web_fetch",
             "citations": {"enabled": True}},
        ]
    m.tokens_in = m.tokens_out = 0
    m.tokens_est = False
    m.searches = {}
    m.cost_usd = 0.0 if m.model in _ANTHROPIC_PRICES else None
    deadline = time.monotonic() + 420
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Claude API research timed out")
        out = _http_json("https://api.anthropic.com/v1/messages", payload, headers,
                         timeout=remaining)
        u = out.get("usage") or {}
        m.searches["api_requests"] = m.searches.get("api_requests", 0) + 1
        if m.cost_usd is not None:
            m.cost_usd += _anthropic_request_cost(m.model, u)
        m.tokens_in += int(u.get("input_tokens", 0))
        m.tokens_out += int(u.get("output_tokens", 0))
        # fallbacks="default" may hand a refused request to another model.
        m.served_model = out.get("model") or m.served_model
        # Cache tokens and server tool calls are billed separately from
        # input_tokens; every pause_turn continuation is its own request.
        extra = {"cache_read_tokens": u.get("cache_read_input_tokens"),
                 "cache_write_tokens": u.get("cache_creation_input_tokens"),
                 **(u.get("server_tool_use") or {})}
        for key, value in extra.items():
            if isinstance(value, int) and value:
                m.searches[key] = m.searches.get(key, 0) + value
        if out.get("stop_reason") != "pause_turn":
            break
        payload["messages"].append({"role": "assistant", "content": out["content"]})
    if out.get("stop_reason") == "refusal":
        category = (out.get("stop_details") or {}).get("category") or "unspecified"
        raise RuntimeError(f"Claude API declined the request (refusal category: {category})")
    if out.get("stop_reason") == "max_tokens":
        raise RuntimeError("Claude API output limit reached; shorten the task and retry")
    return "".join(b.get("text", "") for b in out["content"]
                   if b.get("type") == "text").strip()


def _api_openai_responses(m: Model, prompt: str, web_tools: bool = False) -> str:
    if not m.api_key:
        raise RuntimeError("no OpenAI API key")
    if m.model == "default":
        raise RuntimeError("Choose an explicit model ID before using OpenAI API")
    payload = {"model": m.model, "input": prompt, "store": False,
               "reasoning": {"effort": "medium"}}
    if web_tools:
        payload["tools"] = [{"type": "web_search"}]
    return _responses_call(m, "https://api.openai.com/v1/responses", payload, "OpenAI")


# A turn may run several searches in parallel, so this is a runaway guard,
# not a precise budget (measured 18.10.2026: 2 turns still made 11 searches).
XAI_MAX_TURNS = 3


def _api_xai_responses(m: Model, prompt: str, web_tools: bool = False) -> str:
    """Grok through xAI's Responses API; x_search is what makes Grok the X researcher."""
    if not m.api_key:
        raise RuntimeError("no xAI API key")
    payload = {"model": m.model, "input": prompt, "store": False}
    if web_tools:
        payload["tools"] = [{"type": "web_search"}, {"type": "x_search"}]
        # Every search round re-reads the whole growing context, and X posts are
        # billed per item fetched, so cap the server-side tool rounds.
        payload["max_turns"] = XAI_MAX_TURNS
    return _responses_call(m, "https://api.x.ai/v1/responses", payload, "xAI")


def _responses_call(m: Model, url: str, payload: dict, title: str) -> str:
    out = _http_json(url, payload, {"Authorization": f"Bearer {m.api_key}",
                                    "Content-Type": "application/json"}, timeout=420)
    usage = out.get("usage") or {}
    m.served_model = out.get("model") or ""
    m.tokens_in = int(usage.get("input_tokens", 0))
    m.tokens_out = int(usage.get("output_tokens", 0))
    m.tokens_est = False
    # xAI bills in 1e-10 USD ticks, including cache discounts and search calls.
    if "cost_in_usd_ticks" in usage:
        m.cost_usd = int(usage["cost_in_usd_ticks"]) / 1e10
    m.searches = {k: v for k, v in (usage.get("server_side_tool_usage_details") or {}).items() if v}
    if title == "OpenAI":  # xAI reports its tool calls in the usage block above
        calls = sum(item.get("type") == "web_search_call" for item in out.get("output", []))
        if calls:
            m.searches["web_search_calls"] = calls
    for key, value in (("cached_tokens", (usage.get("input_tokens_details") or {}).get("cached_tokens")),
                       ("reasoning_tokens", (usage.get("output_tokens_details") or {}).get("reasoning_tokens"))):
        if value:
            m.searches[key] = value
    if out.get("status") != "completed":
        raise RuntimeError(f"{title} API response did not complete")
    answer = "\n".join(block.get("text", "")
                       for item in out.get("output", []) if item.get("type") == "message"
                       for block in item.get("content", []) if block.get("type") == "output_text").strip()
    if not answer:
        raise RuntimeError(f"{title} API returned no text")
    return answer


# DeepSeek server-side web tools (since 13.11.2026) run only on Flash; Pro answers
# them with 400 "unavailable for model deepseek-v4-pro" (checked 06.12.2026).
DEEPSEEK_WEB_MODELS = ("deepseek-flash", "deepseek-v4-flash")


def deepseek_web_ok(m: Model | None) -> bool:
    return bool(m) and m.provider == "deepseek" and m.model in DEEPSEEK_WEB_MODELS


def _api_openai_compatible(m: Model, prompt: str, base: str, web_tools: bool = False) -> str:
    if not m.api_key:
        raise RuntimeError("no API key")
    body = {"model": m.model, "messages": [{"role": "user", "content": prompt}], "stream": False}
    if web_tools and deepseek_web_ok(m):
        body["tools"] = [{"type": "deepseek_web_search"}, {"type": "deepseek_read_url"}]
    out = _http_json(
        base.rstrip("/") + "/chat/completions",
        body,
        {"Authorization": f"Bearer {m.api_key}", "Content-Type": "application/json"})
    u = out.get("usage") or {}
    m.tokens_in, m.tokens_out = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
    msg = out["choices"][0]["message"]
    return (msg.get("content") or "").strip() + _deepseek_sources(msg)


def _deepseek_sources(msg: dict) -> str:
    """DeepSeek web tools put citations in `annotations`, not in the text:
    append them as a source list, or the answer reaches the judges without URLs."""
    seen: dict[str, str] = {}
    for a in msg.get("annotations") or []:
        c = a.get("url_citation") or {}
        if c.get("url") and c["url"] not in seen:
            seen[c["url"]] = (c.get("title") or "").strip()
    if not seen:
        return ""
    return "\n\nИсточники:\n" + "\n".join(f"- {t + ' — ' if t else ''}{u}" for u, t in seen.items())


def _api_gemini(m: Model, prompt: str) -> str:
    if not m.api_key:
        raise RuntimeError("no API key")
    out = _http_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{m.model}:generateContent?key={m.api_key}",
        {"contents": [{"parts": [{"text": prompt}]}]},
        {"Content-Type": "application/json"})
    u = out.get("usageMetadata") or {}
    m.tokens_in, m.tokens_out = int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))
    return "".join(p.get("text", "")
                   for p in out["candidates"][0]["content"]["parts"]).strip()


def _find_bin(name: str, explicit: str = "") -> str:
    """Resolve a CLI binary without relying on the caller's PATH (nvm-aware)."""
    if explicit:
        return os.path.expanduser(explicit)
    if (found := shutil.which(name)):
        return found
    node = Path.home() / ".nvm" / "versions" / "node"
    cands = sorted(node.glob(f"*/bin/{name}"))
    return str(cands[-1]) if cands else name


def _bin_ok(binp: str) -> bool:
    return bool(shutil.which(binp)) or os.path.exists(binp)


def _est_tokens(text: str) -> int:
    """Rough char-based token estimate (~4 chars/token) for CLI calls that don't
    report usage. Approximate — flagged with ~ wherever it's shown."""
    return round(len(text) / 4)


def _cli_claude(m: Model, prompt: str, web_tools: bool = False) -> str:
    binp = _find_bin("claude", m.cli_bin)
    if not _bin_ok(binp):
        raise RuntimeError("claude CLI not found — install it and log in "
                           "(run `claude`, then /login)")
    cmd = [binp, "-p", "--model", m.model]
    if web_tools:
        # Let a research run follow and cross-check as many relevant sources as
        # it needs. The subprocess timeout below remains the emergency stop.
        cmd += ["--allowedTools", "WebSearch", "WebFetch"]
    p = subprocess.run(cmd, input=prompt,
                       capture_output=True, text=True, timeout=420)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout or "claude failed").strip()[:400])
    answer = p.stdout.strip()
    m.tokens_in, m.tokens_out, m.tokens_est = _est_tokens(prompt), _est_tokens(answer), True
    return answer


def _cli_codex(m: Model, prompt: str, web_tools: bool = False) -> str:
    binp = _find_bin("codex", m.cli_bin)
    if not _bin_ok(binp):
        raise RuntimeError("codex CLI not found — install it and log in (`codex login`)")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "last.txt"
        cmd = [binp, "exec"]
        # A ChatGPT-plan account has its own entitlement-aware default model.
        # Do not pass API-only model IDs when config asks for that default.
        if m.model and m.model != "default":
            cmd += ["--model", m.model]
        if web_tools:
            # Codex CLI otherwise uses its cached web index by default. Research
            # reviews need current pages; this stays limited to the pipeline.
            cmd += ["-c", 'web_search="live"']
        cmd += ["--sandbox", "read-only", "--skip-git-repo-check", "--cd", td,
                "-o", str(out), "-"]
        p = subprocess.run(
            cmd,
            input=prompt, capture_output=True, text=True, timeout=420)
        if out.exists() and (txt := out.read_text().strip()):
            answer = txt
        elif p.returncode != 0:
            # Codex writes a long run banner before the actionable error. Keep
            # the end, otherwise a model/entitlement error is hidden in the UI.
            detail = (p.stderr or p.stdout or "codex failed").strip()
            detail = "\n".join(detail.splitlines()[-12:])
            raise RuntimeError(detail[-1000:])
        else:
            answer = p.stdout.strip()
        m.tokens_in, m.tokens_out, m.tokens_est = _est_tokens(prompt), _est_tokens(answer), True
        return answer


# Gemini through the Antigravity CLI (`agy`, Google subscription OAuth).
# Measured 20.11.2026 (agy 1.5.13): only Gemini 3.8 Flash was offered.
# 06.12.2026 (agy 1.5.25): Gemini 4 Hydrogen appeared (low/medium/high/xhigh);
# High is used: 5 s on a short answer, ~35 s with web search; XHigh thinks ~4x
# longer and the council waits for its slowest member; web search (search_web) works in print mode, page reading
# (read_url_content) is not used by the model even when `read_url(*)` is
# allowed — kept allowed in case it starts working. A tool the session may
# not use is auto-denied and the answer comes back EMPTY with exit 0, so the
# prompt states the tool rules and an empty answer is an error.
AGY_MODEL = "gemini-4-hydrogen-high"
AGY_SETTINGS = json.dumps({"permissions": {"allow": ["read_url(*)"], "deny": [], "ask": []},
                           "allowNonWorkspaceAccess": False})
AGY_ARG_LIMIT = 100_000  # bytes; Linux caps one argv string at 128 KiB


def _cli_agy(m: Model, prompt: str, web_tools: bool = False) -> str:
    binp = _find_bin("agy", m.cli_bin)
    if not _bin_ok(binp):
        raise RuntimeError("agy CLI not found — install Antigravity CLI and sign in with Google")
    rule = ("\n\n[Tools: you may use web search (search_web) and page reading (read_url_content) "
            "if available. Never run terminal commands; never read or write files.]" if web_tools
            else "\n\n[Tools: answer from your knowledge and the material above; do not use any tools.]")
    text = prompt + rule
    with tempfile.TemporaryDirectory() as td:
        # Empty throwaway workspace; long prompts go in as a file there.
        if len(text.encode()) > AGY_ARG_LIMIT:
            (Path(td) / "task.md").write_text(text)
            text = ("The whole task is in the file task.md in the current directory. Read it with "
                    "view_file and do exactly what it says. Never run terminal commands; do not "
                    "read or write any other file." + (" Web search is allowed." if web_tools else ""))
        cmd = [binp, "--model", m.model, "--sandbox", "--output-format", "json",
               "--print-timeout", "400s", "--settings", AGY_SETTINGS, f"--print={text}"]
        p = subprocess.run(cmd, cwd=td, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=420)
    data = None
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                data = json.loads(line)
                break
            except ValueError:
                continue
    if data is None:
        raise RuntimeError((p.stderr or p.stdout or "agy failed").strip()[-400:])
    if data.get("status") != "SUCCESS":
        raise RuntimeError(f"agy: {data.get('error') or data.get('status')}"[:400])
    answer = (data.get("response") or "").strip()
    if not answer:
        denied = ", ".join(d.get("action", "?") for d in data.get("denied_actions") or [])
        raise RuntimeError("Gemini (agy) вернул пустой ответ" +
                           (f": модель потянулась к запрещённому инструменту ({denied})" if denied else ""))
    usage = data.get("usage") or {}
    m.tokens_in = int(usage.get("input_tokens", 0)) + int(usage.get("cache_read_tokens", 0))
    m.tokens_out = int(usage.get("output_tokens", 0))
    m.served_model = m.model
    return answer


def call_model(m: Model, prompt: str, web_tools: bool = False) -> str:
    if m.auth == "cli":
        if m.provider == "anthropic":
            return _cli_claude(m, prompt, web_tools)
        if m.provider == "openai":
            return _cli_codex(m, prompt, web_tools)
        if m.provider == "gemini":
            return _cli_agy(m, prompt, web_tools)
        raise RuntimeError(f"auth=cli unsupported for provider '{m.provider}'")
    # auth == api
    if m.provider == "anthropic":
        return _api_anthropic(m, prompt, web_tools)
    if m.provider == "openai":
        return _api_openai_responses(m, prompt, web_tools)
    if m.provider == "xai":
        return _api_xai_responses(m, prompt, web_tools)
    if m.provider == "deepseek":
        return _api_openai_compatible(m, prompt, "https://api.deepseek.com", web_tools)
    if m.provider == "gemini":
        return _api_gemini(m, prompt)
    raise RuntimeError(f"unknown provider '{m.provider}'")


def run_model(m: Model, prompt: str, web_tools: bool = False) -> Model:
    t0 = time.time()
    try:
        m.answer = call_model(m, prompt, web_tools)
    except urllib.error.HTTPError as e:
        m.error = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
    except Exception as e:  # noqa: BLE001
        m.error = str(e)[:400]
    m.seconds = time.time() - t0
    return m


# --- judge ------------------------------------------------------------------

JUDGE_PROMPT = """\
You are the judge. A question was put to a panel of AI models. Your job is NOT \
to repeat them but to synthesize their answers into something useful.

Be concise and concrete. Structure your reply:

1. **Agreement** — where the panel converges (1-3 points).
2. **Disagreement** — where models contradict each other, and who claims what.
3. **Verdict** — your recommendation with reasoning. If information is missing, \
say exactly what's missing instead of padding.

If one of the panel answers is your own earlier answer, judge it as critically \
as the rest.

=== QUESTION ===
{question}

=== PANEL ANSWERS ===
{answers}
"""


def run_judge(judge: Model, question: str, panel: list[Model]) -> str:
    blocks = [f"--- {m.name} ({m.model}) ---\n{m.answer}"
              for m in panel if not m.error]
    if not blocks:
        return "(no successful panel answers — nothing to judge)"
    prompt = JUDGE_PROMPT.format(question=question, answers="\n\n".join(blocks))
    try:
        return call_model(judge, prompt)
    except Exception as e:  # noqa: BLE001
        return f"(judge failed: {str(e)[:300]})"


def token_rows(panel_snapshot, judge, use_judge):
    """Build (label, in, out, estimated) rows for the token summary.

    panel_snapshot is captured BEFORE the judge runs: a judge that reuses a
    panelist (judge.use = name) shares its Model object, so the judge call would
    otherwise overwrite that panelist's own counts."""
    rows = [(name, ti, to, est) for (name, ti, to, est, err) in panel_snapshot
            if not err and (ti or to)]
    if use_judge and judge is not None and (judge.tokens_in or judge.tokens_out):
        rows.append((f"judge:{judge.name}", judge.tokens_in, judge.tokens_out, judge.tokens_est))
    return rows


def format_token_table(rows) -> list[str]:
    """Aligned console lines for the token rows, with a total at the bottom."""
    w = max([len(r[0]) for r in rows] + [len("total")])
    lines = []
    for label, ti, to, est in rows:
        mark = "~" if est else " "
        lines.append(f"  {mark}{label:<{w}}  in {ti:>8,}  out {to:>8,}  ({ti + to:>9,})")
    ti, to = sum(r[1] for r in rows), sum(r[2] for r in rows)
    lines.append(f"   {'total':<{w}}  in {ti:>8,}  out {to:>8,}  ({ti + to:>9,})")
    return lines


# --- interactive checkbox picker -------------------------------------------

def pick(items: list[str], preselected: list[bool], title: str) -> list[bool]:
    """Return a bool mask. curses checkboxes, numbered fallback otherwise."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return preselected
    try:
        return _pick_curses(items, preselected, title)
    except Exception:  # noqa: BLE001 — curses unavailable/odd terminal
        return _pick_numbered(items, preselected, title)


def _pick_curses(items, preselected, title):
    import curses

    def run(stdscr):
        curses.curs_set(0)
        sel = list(preselected)
        pos = 0
        while True:
            stdscr.erase()
            stdscr.addstr(0, 0, title)
            stdscr.addstr(1, 0, "↑/↓ move · space toggle · a all · n none · enter ok · q cancel")
            for i, it in enumerate(items):
                mark = "[x]" if sel[i] else "[ ]"
                line = f" {mark} {it}"
                if i == pos:
                    stdscr.addstr(3 + i, 0, line, curses.A_REVERSE)
                else:
                    stdscr.addstr(3 + i, 0, line)
            stdscr.refresh()
            k = stdscr.getch()
            if k in (curses.KEY_UP, ord("k")):
                pos = (pos - 1) % len(items)
            elif k in (curses.KEY_DOWN, ord("j")):
                pos = (pos + 1) % len(items)
            elif k == ord(" "):
                sel[pos] = not sel[pos]
            elif k == ord("a"):
                sel = [True] * len(items)
            elif k == ord("n"):
                sel = [False] * len(items)
            elif k in (curses.KEY_ENTER, 10, 13):
                return sel
            elif k in (ord("q"), 27):
                return preselected
    return curses.wrapper(run)


def _pick_numbered(items, preselected, title):
    sel = list(preselected)
    while True:
        print(f"\n{title}")
        for i, it in enumerate(items):
            print(f"  {i + 1}. [{'x' if sel[i] else ' '}] {it}")
        raw = input("Toggle numbers (comma-sep), 'a' all, 'n' none, Enter to confirm: ").strip()
        if raw == "":
            return sel
        if raw.lower() == "a":
            sel = [True] * len(items); continue
        if raw.lower() == "n":
            sel = [False] * len(items); continue
        for part in raw.replace(",", " ").split():
            if part.isdigit() and 1 <= int(part) <= len(items):
                sel[int(part) - 1] = not sel[int(part) - 1]


# --- interactive setup wizard ----------------------------------------------

PROVIDERS_META = {
    "anthropic": {"label": "Anthropic (Claude)", "cli": "claude",
                  "default_model": "claude-opus-4-8", "default_name": "claude"},
    "openai":    {"label": "OpenAI (GPT)", "cli": "codex",
                  "default_model": "gpt-5.5", "default_name": "gpt"},
    "gemini":    {"label": "Google (Gemini)", "cli": None,
                  "default_model": "gemini-2.5-flash", "default_name": "gemini"},
    "xai":       {"label": "xAI (Grok)", "cli": None,
                  "default_model": "grok-4.7", "default_name": "grok"},
    "deepseek":  {"label": "DeepSeek", "cli": None,
                  "default_model": "deepseek-v4-pro", "default_name": "deepseek"},
}


CLI_INFO = {
    "anthropic": {"bin": "claude", "creds": "~/.claude/.credentials.json",
                  "login": "run `claude`, then /login"},
    "openai":    {"bin": "codex", "creds": "~/.codex/auth.json",
                  "login": "run `codex login`"},
}


def _check_cli(provider: str) -> None:
    """Tell the user if the chosen CLI is missing or not logged in."""
    info = CLI_INFO.get(provider)
    if not info:
        return
    binp = _find_bin(info["bin"])
    installed = _bin_ok(binp)
    logged_in = Path(os.path.expanduser(info["creds"])).exists()
    if installed and logged_in:
        print(f"{GRN}  ✓ {info['bin']} is installed and logged in.{RST}")
    elif not installed:
        print(f"{YEL}  ! {info['bin']} CLI not found. Install it, then {info['login']} "
              f"— required before quorum can use this model.{RST}")
    else:
        print(f"{YEL}  ! {info['bin']} is installed but not logged in. "
              f"{info['login'].capitalize()} before using quorum.{RST}")


def _ask(prompt: str, default: str = "") -> str:
    s = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
    return s or default


def _yesno(prompt: str, default: bool = True) -> bool:
    s = input(f"{prompt} [{'Y/n' if default else 'y/N'}]: ").strip().lower()
    return default if not s else s.startswith("y")


def _toml_str(v: str) -> str:
    return json.dumps(v)  # JSON string == valid TOML basic string for plain text


def run_setup() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("setup needs an interactive terminal.")
    print(f"{BOLD}quorum setup{RST} — let's build your config.\n")
    if CONFIG_PATH.exists() and not _yesno(
            f"Config already exists at {CONFIG_PATH}. Overwrite?", False):
        print("Aborted."); return

    entries = []
    for prov, meta in PROVIDERS_META.items():
        print(f"\n{BOLD}{CYA}{meta['label']}{RST}")
        if not _yesno("  Include it on the panel?", True):
            continue
        auth = "api"
        if meta["cli"]:
            print(f"  Auth: [1] API key   [2] Local CLI login "
                  f"({meta['cli']} — uses your subscription/login)")
            auth = "cli" if _ask("  Choose 1 or 2", "1") == "2" else "api"
            if auth == "cli":
                _check_cli(prov)
        name = meta["default_name"]  # auto — one provider, one fixed label
        model = _ask("  Model id", meta["default_model"])
        e = {"name": name, "provider": prov, "model": model, "auth": auth}
        if auth == "api":
            key = getpass.getpass(
                "  Paste API key (hidden; blank = read from env later): ").strip()
            e["api_key"] = key or f"env:{prov.upper()}_API_KEY"
        entries.append(e)

    if not entries:
        sys.exit("No providers selected — nothing to write.")

    print(f"\n{BOLD}Judge{RST} — who synthesizes the panel?")
    names = [e["name"] for e in entries]
    for i, n in enumerate(names, 1):
        print(f"  {i}. {n}")
    print("  0. no judge (raw answers only)")
    choice = _ask("  Choose by number", "1")
    judge_use = names[int(choice) - 1] if (
        choice.isdigit() and 1 <= int(choice) <= len(names)) else None

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# quorum config — generated by `quorum --setup`.",
             "# Keys live here; this file is chmod 600. Keep it private.", ""]
    for e in entries:
        lines += ["[[panel]]",
                  f"name = {_toml_str(e['name'])}",
                  f"provider = {_toml_str(e['provider'])}",
                  f"model = {_toml_str(e['model'])}",
                  f"auth = {_toml_str(e['auth'])}"]
        if "api_key" in e:
            lines.append(f"api_key = {_toml_str(e['api_key'])}")
        lines += ["enabled = true", ""]
    lines.append("[judge]")
    if judge_use:
        lines += ["enabled = true", f"use = {_toml_str(judge_use)}"]
    else:
        lines.append("enabled = false")
    CONFIG_PATH.write_text("\n".join(lines) + "\n")
    os.chmod(CONFIG_PATH, 0o600)
    print(f"\n{GRN}Wrote {CONFIG_PATH} (chmod 600).{RST}")

    if _yesno("Install a `quorum` command in ~/.local/bin?", True):
        binp = Path.home() / ".local" / "bin"
        binp.mkdir(parents=True, exist_ok=True)
        w = binp / "quorum"
        w.write_text(f'#!/usr/bin/env bash\n'
                     f'exec python3 "{Path(__file__).resolve()}" "$@"\n')
        os.chmod(w, 0o755)
        print(f"{GRN}Installed {w}.{RST}")
        if str(binp) not in os.environ.get("PATH", "").split(":"):
            print(f"{YEL}Note: {binp} is not in your PATH. Add to ~/.bashrc:\n"
                  f'  export PATH="$HOME/.local/bin:$PATH"{RST}')
    print(f"\n{BOLD}Done.{RST} Try:  quorum \"your question\"")


# --- web UI launcher (optional, needs requirements-web.txt) -----------------

def run_web(port: int) -> None:
    if not CONFIG_PATH.exists():
        sys.exit(f"{RED}No config:{RST} {CONFIG_PATH}. Run `quorum --setup` first.")
    try:
        import uvicorn
        import webapp
    except ImportError as e:
        sys.exit(f"{RED}Web UI needs extra packages.{RST} Install once:\n"
                 f"  pip install -r requirements-web.txt\n  (missing: {e.name})")
    import threading
    import webbrowser
    url = f"http://127.0.0.1:{port}"
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"{BOLD}quorum web UI{RST} → {url}   (Ctrl-C to stop)")
    uvicorn.run(webapp.app, host="127.0.0.1", port=port, log_level="warning")


# --- main -------------------------------------------------------------------

def read_question(args) -> str:
    parts = []
    if args.question:
        parts.append(" ".join(args.question))
    if args.file:
        parts.append(Path(args.file).read_text())
    if args.context:
        parts.append(f"\n\n--- CONTEXT ({args.context}) ---\n"
                     + Path(args.context).read_text())
    if not parts and not sys.stdin.isatty():
        parts.append(sys.stdin.read())
    q = "\n".join(parts).strip()
    if not q:
        sys.exit(f"{RED}Empty question.{RST} Pass text, -f FILE, or pipe via stdin.")
    return q


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="quorum",
        description="Ask a panel of LLMs and get a judge's synthesis.")
    ap.add_argument("question", nargs="*", help="the question")
    ap.add_argument("-f", "--file", help="read the question from a file")
    ap.add_argument("-c", "--context", help="attach a file as context")
    ap.add_argument("--panel", help="comma-separated panelist names (skip the picker)")
    ap.add_argument("--judge", help="judge by panelist name (overrides config)")
    ap.add_argument("--no-judge", action="store_true", help="skip synthesis")
    ap.add_argument("--pick", action="store_true",
                    help="force the interactive picker even with --panel")
    ap.add_argument("--save", help="write the transcript to PATH (.md)")
    ap.add_argument("--list", action="store_true", help="list configured models and exit")
    ap.add_argument("--setup", action="store_true",
                    help="interactive wizard: build the config and install the command")
    ap.add_argument("--web", action="store_true",
                    help="launch the local web UI in your browser (needs requirements-web.txt)")
    ap.add_argument("--port", type=int, default=8765, help="web UI port (default 8765)")
    args = ap.parse_args()

    if args.setup or args.question == ["setup"]:
        run_setup()
        return

    if args.web:
        run_web(args.port)
        return

    if not CONFIG_PATH.exists():
        if sys.stdin.isatty() and sys.stdout.isatty():
            print(f"No config at {CONFIG_PATH}.")
            if _yesno("Run the setup wizard now?", True):
                run_setup()
            return
        sys.exit(f"{RED}No config:{RST} {CONFIG_PATH}. Run `quorum --setup`.")

    cfg = load_config()

    if args.list:
        for m in cfg.panel:
            flag = "" if m.enabled else " (disabled)"
            print(f"  {m.name:14} {m.provider}/{m.model}  [{m.auth}]{flag}")
        if cfg.judge:
            print(f"  judge → {cfg.judge.name} ({cfg.judge.provider}/{cfg.judge.model})")
        return

    question = read_question(args)

    # choose the panel
    available = [m for m in cfg.panel if m.enabled]
    if not available:
        sys.exit(f"{RED}No enabled models in config.{RST}")
    if args.panel:
        want = {n.strip() for n in args.panel.split(",")}
        panel = [m for m in available if m.name in want]
    elif sys.stdin.isatty() and sys.stdout.isatty():
        labels = [f"{m.name}  ({m.provider}/{m.model}, {m.auth})" for m in available]
        mask = pick(labels, [True] * len(available), "Select panel models:")
        panel = [m for m, on in zip(available, mask) if on]
    else:
        panel = available
    if args.pick and not args.panel:
        pass  # picker already ran above
    if not panel:
        sys.exit(f"{RED}No panelists selected.{RST}")

    # judge
    judge = cfg.judge
    if args.judge:
        judge = next((m for m in cfg.panel if m.name == args.judge), None)
        if judge is None:
            sys.exit(f"{RED}--judge '{args.judge}' matches no configured model.{RST}")
    use_judge = cfg.judge_enabled and not args.no_judge and judge is not None

    print(f"{BOLD}Question:{RST} {question[:200]}{'…' if len(question) > 200 else ''}")
    print(f"{DIM}Panel: {', '.join(m.name for m in panel)}"
          f"{f' · judge: {judge.name}' if use_judge else ''}{RST}\n")

    with ThreadPoolExecutor(max_workers=len(panel)) as ex:
        futs = {ex.submit(run_model, m, question): m for m in panel}
        for fut in as_completed(futs):
            m = fut.result()
            mark = f"{RED}✗{RST}" if m.error else f"{GRN}✓{RST}"
            print(f"{mark} {m.name} ({m.seconds:.1f}s)")

    print()
    for m in panel:
        print(f"{BOLD}{CYA}━━━ {m.name} ({m.provider}/{m.model}) ━━━{RST}")
        print(f"{RED}ERROR: {m.error}{RST}\n" if m.error else render_md(m.answer) + "\n")

    # snapshot panel token usage now — a reused judge shares a panelist's object
    # and the judge call below would overwrite its counts.
    panel_snapshot = [(m.name, m.tokens_in, m.tokens_out, m.tokens_est, bool(m.error))
                      for m in panel]

    judge_text = ""
    if use_judge:
        print(f"{BOLD}{YEL}━━━ JUDGE ({judge.name}: {judge.provider}/{judge.model}) ━━━{RST}")
        judge_text = run_judge(judge, question, panel)
        print(render_md(judge_text) + "\n")

    rows = token_rows(panel_snapshot, judge, use_judge)
    if rows:
        print(f"{BOLD}{CYA}━━━ TOKENS ━━━{RST}")
        for ln in format_token_table(rows):
            print(ln)
        if any(est for *_, est in rows):
            print(f"{DIM}  ~ estimated (CLI reports no usage; ~4 chars/token).{RST}")
        print()

    if args.save:
        md = [f"# quorum\n", f"## Question\n\n{question}\n"]
        for m in panel:
            md.append(f"## {m.name} ({m.provider}/{m.model}) — {m.seconds:.1f}s\n")
            md.append(f"```\nERROR: {m.error}\n```\n" if m.error else m.answer + "\n")
        if judge_text:
            md.append(f"## Judge ({judge.name})\n\n{judge_text}\n")
        if rows:
            md.append("## Tokens\n")
            md.append("| | in | out | total |\n|---|--:|--:|--:|")
            for label, ti, to, est in rows:
                md.append(f"| {'~' if est else ''}{label} | {ti:,} | {to:,} | {ti + to:,} |")
            sin, sout = sum(r[1] for r in rows), sum(r[2] for r in rows)
            md.append(f"| **total** | **{sin:,}** | **{sout:,}** | **{sin + sout:,}** |\n")
        Path(os.path.expanduser(args.save)).write_text("\n".join(md))
        print(f"{DIM}Saved: {args.save}{RST}")

    # exit code: 0 all ok, 1 some failed, 2 all failed
    failed = [m for m in panel if m.error]
    ok = [m for m in panel if not m.error]
    print()
    if not failed:
        print(f"{GRN}All answered: {len(ok)}/{len(panel)}.{RST}")
        sys.exit(0)
    why = lambda m: " ".join(m.error.split())[:140]
    if not ok:
        print(f"{RED}{BOLD}ALL models failed ({len(failed)}/{len(panel)}) — result unreliable.{RST}")
        for m in failed:
            print(f"{RED}  ✗ {m.name}: {why(m)}{RST}")
        sys.exit(2)
    print(f"{YEL}{BOLD}Failed {len(failed)}/{len(panel)}: "
          f"{', '.join(m.name for m in failed)} (judged without them).{RST}")
    for m in failed:
        print(f"{YEL}  ✗ {m.name}: {why(m)}{RST}")
    sys.exit(1)


if __name__ == "__main__":
    main()
