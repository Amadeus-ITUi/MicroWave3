from __future__ import annotations

import argparse
import os

import uvicorn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Microwave relay server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--db", default="./relay_server/relay.db")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["RELAY_DB_PATH"] = args.db
    uvicorn.run("relay_server.app:app", host=args.host, port=args.port, log_level="info")
