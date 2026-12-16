# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import Request
from starlette.responses import JSONResponse

from vllm.logger import init_logger

from ..error_response import create_error_response

logger = init_logger(__name__)


async def exception_handler(req: Request, exc: Exception):
    request_id = (
        req.state.request_metadata.request_id
        if hasattr(req.state, "request_metadata")
        else None
    )
    # The reason must reach the log even without --log-error-stack: a request
    # rejected for its length otherwise prints nothing and looks like no reply.
    logger.warning(
        "Rejected request %s: %s: %s", request_id, type(exc).__name__, exc
    )
    if req.app.state.args.log_error_stack:
        logger.error("Exception caught. Request id: %s", request_id)

    err = create_error_response(exc)
    return JSONResponse(err.model_dump(), status_code=err.error.code)
