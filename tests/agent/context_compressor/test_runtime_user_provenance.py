"""Runtime notices must not become user quotations or task anchors (#164202)."""

import pytest

from agent.context_compressor import (
    MAX_ITERATIONS_SUMMARY_REQUEST,
    ContextCompressor,
    _build_verbatim_user_section,
)
from agent.conversation_compression import _is_real_user_message
from session_rules.turns import (
    COMPRESSION_CONTINUATION_USER_CONTENT,
    _CODEX_INCOMPLETE_NUDGE,
    _is_real_user_turn,
)


@pytest.mark.parametrize("prefix", ["", "[Sat 2026-12-05 01:26:54 CST] ", "[2026-12-05T01:26:54+08:00] ",
                                    "[Sat 2026-12-05 01:26:54 CST] [2026-12-05T01:26:54+08:00] "])
@pytest.mark.parametrize("notice_text", [MAX_ITERATIONS_SUMMARY_REQUEST, COMPRESSION_CONTINUATION_USER_CONTENT,
                                       _CODEX_INCOMPLETE_NUDGE])
def test_runtime_notice_never_becomes_the_users_words(prefix, notice_text):
    actual_request = "[Sat 2026-12-05 01:25:56 CST] Explain the failing deployment"
    messages = [
        {"role": "user", "content": actual_request},
        {"role": "user", "content": prefix + notice_text},
    ]
    notice = messages[-1]

    section = _build_verbatim_user_section(messages)
    assert actual_request in section
    assert notice_text.splitlines()[0] not in section
    assert not _is_real_user_turn(notice)
    assert not _is_real_user_message(notice)
    snapshot = ContextCompressor._latest_user_task_snapshot(messages)
    assert actual_request in snapshot
    assert notice_text not in snapshot
    assert ContextCompressor._latest_user_task_snapshot([notice]) is None


def test_a_timestamped_human_message_resembling_a_notice_is_preserved():
    request = "[Sat 2026-12-05 01:26:54 CST] " + MAX_ITERATIONS_SUMMARY_REQUEST + " Why did this happen?"
    message = {"role": "user", "content": request}

    assert _is_real_user_turn(message)
    assert _is_real_user_message(message)
    assert "Why did this happen?" in _build_verbatim_user_section([message])
    assert request.replace("\n", " ") in ContextCompressor._latest_user_task_snapshot([message])
