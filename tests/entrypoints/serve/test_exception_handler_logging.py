"""A rejected request leaves its reason in the log, not only in the reply.

Before this line the handler's only log call sat behind `--log-error-stack`, so
a request rejected for its length produced no server-side reason at all.
"""

import asyncio
import logging
from types import SimpleNamespace

from vllm.entrypoints.serve.exception_handling.handlers.exception import (
    exception_handler,
)
from vllm.exceptions import VLLMValidationError


def _request(log_error_stack: bool = False):
    return SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                args=SimpleNamespace(log_error_stack=log_error_stack)
            )
        ),
        state=SimpleNamespace(),
    )


def _lines(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if "Rejected request" in record.getMessage()
    ]


def test_the_reason_is_logged_without_the_stack_flag(caplog):
    with caplog.at_level(logging.WARNING):
        response = asyncio.run(
            exception_handler(
                _request(),
                VLLMValidationError(
                    "maximum context length is 134400 tokens",
                    parameter="input_tokens",
                    value=134401,
                ),
            )
        )
    assert response.status_code == 400
    lines = _lines(caplog)
    assert len(lines) == 1, lines
    assert "134400 tokens" in lines[0], lines


def test_the_logged_text_is_the_exception_s_own_message(caplog):
    """Guards against logging a fixed phrase instead of the reason."""
    with caplog.at_level(logging.WARNING):
        asyncio.run(
            exception_handler(
                _request(),
                VLLMValidationError("prompt exceeds 803140 characters"),
            )
        )
    line = _lines(caplog)[0]
    assert "803140 characters" in line, line
    assert "VLLMValidationError" in line, line


def test_the_stack_flag_still_adds_its_own_line(caplog):
    with caplog.at_level(logging.WARNING):
        asyncio.run(
            exception_handler(
                _request(log_error_stack=True),
                VLLMValidationError("too long"),
            )
        )
    assert len(_lines(caplog)) == 1, _lines(caplog)
    assert any(
        "Exception caught. Request id" in record.getMessage()
        for record in caplog.records
    ), [record.getMessage() for record in caplog.records]
