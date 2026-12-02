"""TEMPORARY wine2e proof for #153063 (never merges): loop lag and profile-file opens on the event
loop of a real six-profile gateway, with and without emulated per-open AV latency. Writes one JSON
per leg to ``wine2e-out/`` at the repo root; always passes (the verdict is the sibling test)."""

from __future__ import annotations

import json
import sys
import time

import pytest

from tests.e2e.core.chaos import _gateway_fake_platform as fake_platform
from tests.e2e.core.chaos._gateway_harness import GatewayProc
from tests.e2e.core.chaos._helpers import REPO_ROOT, chaos_config, new_tag
from tests.fakes.fake_llm_provider import FakeLLMServer, Text

PROFILES = ("data-steward", "dev_coder", "dev_explorer", "dev_reviewer", "media-ops")
CHATS = ("chaos-chat", *(f"chat-{p}" for p in PROFILES))


def _routes() -> str:
    return "".join(
        f"    - name: r-{p}\n      platform: {fake_platform.PLATFORM_NAME}\n      chat_id: chat-{p}\n      profile: {p}\n"
        for p in PROFILES)


def _round(gw, label):
    marks = []
    for chat in CHATS:
        marks.append((chat, gw.mark()))
        gw.send_user(f"{label} on {chat}", chat=chat)
    for chat, since in marks:
        assert gw.wait_for(lambda e, c=chat: e.ev == "send" and e.data.get("chat") == c
                           and "loop probe reply" in (e.data.get("text") or ""), 180, chat, since=since)


def _audit(gw, op):
    since = gw.mark()
    gw.send_op(op)
    return gw.wait_for(lambda e: e.ev == op, 30, op, since=since).data


@pytest.mark.parametrize("slow_ms", [0, 50, 250])
def test_wine2e_loop_probe(tmp_path, slow_ms):
    srv = FakeLLMServer(script=lambda _rec: Text("loop probe reply"), aux=lambda _rec: Text("loop probe reply"))
    srv.start()
    extra = "gateway:\n  multiplex_profiles: true\n  loop_watchdog: false\n  profile_routes:\n" + _routes()
    gw = GatewayProc(tmp_path, srv.base_url, tag=new_tag(), extra_config=extra, extra_env={
        fake_platform.LOOP_AUDIT_ENV: "1", fake_platform.LOOP_AUDIT_SLOW_ENV: str(slow_ms)})
    for name in PROFILES:
        home = gw.hermes_home / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(chaos_config(srv.base_url), encoding="utf-8")
        (home / ".env").write_text(f"OPENAI_API_KEY=sk-fake-{name}\n{fake_platform.ALLOW_ALL_ENV}=true\n",
                                   encoding="utf-8")
    try:
        gw.start()
        _round(gw, "warm-up")
        _audit(gw, "audit_reset")
        hb_from = gw.mark()
        t0 = time.monotonic()
        for n in range(3):
            _round(gw, f"turn {n}")
        wall = time.monotonic() - t0
        opens = _audit(gw, "audit")["opens"]
        gaps = sorted(float(e.data.get("max_gap") or 0) for e in gw.events_between(hb_from) if e.ev == "hb")
    finally:
        gw.stop()
        srv.stop()
    result = {"platform": sys.platform, "profiles": 1 + len(PROFILES), "turns": 3 * len(CHATS),
              "slow_open_ms": slow_ms, "loop_profile_file_opens": len(opens),
              "max_loop_gap_s": gaps[-1] if gaps else 0.0,
              "p90_loop_gap_s": gaps[int(0.9 * (len(gaps) - 1))] if gaps else 0.0,
              "turn_rounds_wall_s": round(wall, 2),
              "first_stack": opens[0]["stack"] if opens else []}
    out = REPO_ROOT / "wine2e-out"
    out.mkdir(exist_ok=True)
    (out / f"loop_probe_{slow_ms}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
