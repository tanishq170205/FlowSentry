from __future__ import annotations

import argparse
import json
from pathlib import Path

from flowsentry.config import Settings
from flowsentry.ingestion.elliptic import EllipticLoader
from flowsentry.ingestion.paysim import generate_paysim_stream
from flowsentry.training.train import train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="flowsentry")
    subparsers = parser.add_subparsers(dest="command", required=True)
    simulate = subparsers.add_parser("simulate")
    simulate.add_argument("--rows", type=int, default=20_000)
    simulate.add_argument("--output", default="data/raw/paysim/paysim.csv")
    process = subparsers.add_parser("process-elliptic")
    process.add_argument("--input", default="data/raw/elliptic")
    process.add_argument("--output", default="data/processed/elliptic")
    train = subparsers.add_parser("train")
    train.add_argument("--smoke", action="store_true")
    serve = subparsers.add_parser("serve")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "simulate":
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        generate_paysim_stream(args.rows).to_csv(output, index=False)
        print(output)
    elif args.command == "process-elliptic":
        written = EllipticLoader(args.input).write_processed(args.output)
        print(f"wrote {len(written)} snapshots")
    elif args.command == "train":
        print(json.dumps(train_pipeline(Settings.load(), smoke=args.smoke), indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("flowsentry.serving.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
