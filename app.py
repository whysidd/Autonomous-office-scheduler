# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
server/app.py — autonomous_office_scheduler
============================================
FastAPI application shell consumed by the OpenEnv runtime.

OpenEnv deployment checklist satisfied by this file:
  ✅  `app`    — module-level FastAPI instance (for `app: server.app:app`)
  ✅  `main()` — callable function at module level (for python_module mode)
  ✅  `if __name__ == '__main__'` guard (required by openenv validate)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lifespan (replaces deprecated @app.on_event)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Autonomous Office Scheduler server starting up.")
    yield
    logger.info("Autonomous Office Scheduler server shutting down.")


# ---------------------------------------------------------------------------
# FastAPI application instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Autonomous Office Scheduler",
    description=(
        "OpenEnv reinforcement-learning environment for training agents to "
        "manage office calendars, alarms, and staff communication."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root() -> JSONResponse:
    return JSONResponse({
        "service": "autonomous_office_scheduler",
        "status": "ok",
        "version": "0.1.0",
        "docs": "/docs",
    })


@app.get("/ping", include_in_schema=False)
async def ping() -> JSONResponse:
    """Liveness probe used by Docker HEALTHCHECK and openenv validate."""
    return JSONResponse({"pong": True})



# ---------------------------------------------------------------------------
# main() — REQUIRED by OpenEnv python_module + uv_run deployment modes
# The openenv validator checks that this function exists and is callable.
# ---------------------------------------------------------------------------

def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Launch the Uvicorn server. Called by `uv run server` and openenv."""
    uvicorn.run(
        "server.app:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


# ---------------------------------------------------------------------------
# REQUIRED guard — openenv validate checks for this exact pattern
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the Office Scheduler env server.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()

    main(host=args.host, port=args.port)