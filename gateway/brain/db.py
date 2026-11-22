"""Postgres access for the gateway (role brain_gateway; password from config/secrets.env)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import psycopg

SECRETS = Path.home() / "brain/config/secrets.env"


@lru_cache(maxsize=1)
def secrets() -> dict[str, str]:
    vals = {}
    for line in SECRETS.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    return vals


@lru_cache(maxsize=1)
def dsn() -> str:
    if os.getenv("BRAIN_PG_DSN"):
        return os.environ["BRAIN_PG_DSN"]
    vals = {}
    for line in SECRETS.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    return f"postgresql://brain_gateway:{vals['PG_GATEWAY_PASSWORD']}@127.0.0.1:5432/brain"


def connect(**kw) -> psycopg.Connection:
    return psycopg.connect(dsn(), **kw)


async def aconnect(**kw) -> psycopg.AsyncConnection:
    return await psycopg.AsyncConnection.connect(dsn(), **kw)
