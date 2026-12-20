"""PPE Guard command line: run, serve, benchmark, prepare-data, train, evaluate."""

from __future__ import annotations

import argparse
import logging

from ppe_guard.config import load_config

COMPUTE_UNITS = ["cpu_only", "cpu_and_gpu", "cpu_and_ne", "all"]


def _cmd_run(args: argparse.Namespace) -> None:
    from ppe_guard.pipeline import run  # lazy import: torch loads only when needed

    cfg = load_config(args.config)
    # CLI flags override the YAML file (handy for quick experiments).
    if args.source is not None:
        cfg.source.uri = args.source
    if args.weights is not None:
        cfg.model.weights = args.weights
    if args.device is not None:
        cfg.model.device = args.device
    if args.compute_units is not None:
        cfg.model.compute_units = args.compute_units
    if args.save is not None:
        cfg.output.save_path = args.save
    if args.max_frames is not None:
        cfg.source.max_frames = args.max_frames
    if args.no_display:
        cfg.output.display = False
    if args.events is not None:
        cfg.output.events_path = args.events
    if args.no_tracking:
        cfg.tracker.enabled = False
    run(cfg)


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from ppe_guard.service import create_app

    cfg = load_config(args.config)
    if args.weights is not None:
        cfg.model.weights = args.weights
    cfg.output.display = False
    # Without -s the server starts idle; the dashboard lets the user pick a source.
    app = create_app(cfg, initial_source=args.source, loop_initial=not args.once)
    # Default host is localhost: there is no authentication yet (see docs/05-service.md).
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _cmd_benchmark(args: argparse.Namespace) -> None:
    from ppe_guard.benchmark import run_benchmarks

    results = run_benchmarks(
        weights=args.weights,
        devices=args.devices,
        source=args.source,
        runs=args.runs,
        image_size=args.imgsz,
        tag=args.tag,
        compute_units=args.compute_units,
    )
    for r in results:
        print(f"{r.weights:>12} {r.device:>4}  mean {r.mean_ms:6.2f} ms  "
              f"p95 {r.p95_ms:6.2f} ms  {r.fps:6.1f} FPS")
    print(f"Saved benchmarks/{args.tag}.json and .md")


def _cmd_prepare(args: argparse.Namespace) -> None:
    from pathlib import Path

    import yaml

    from ppe_guard.dataset import prepare

    names = yaml.safe_load(Path(args.source_yaml).read_text())["names"]
    report = prepare(
        Path(args.source), names, Path(args.out), Path(args.report), args.test_count, args.seed
    )
    for key, value in report.items():
        if key != "manifest":
            print(f"{key}: {value}")


def _cmd_train(args: argparse.Namespace) -> None:
    from ppe_guard.train import train

    best = train(
        args.data, args.weights, args.name, args.epochs, args.patience, args.batch,
        args.imgsz, args.device, args.seed, args.fraction,
    )
    print(f"Best weights: {best}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    import json

    from ppe_guard.evaluate import evaluate

    report = evaluate(
        args.weights, args.data, args.split, args.device, args.imgsz, tag=args.tag
    )
    print(json.dumps(report, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ppe-guard", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run detection on a video, webcam or stream")
    r.add_argument("-c", "--config", default="configs/default.yaml")
    r.add_argument("-s", "--source", help="File path, URL, or webcam index (overrides config)")
    r.add_argument("-w", "--weights")
    r.add_argument("-d", "--device", choices=["auto", "cpu", "mps"])
    r.add_argument("--compute-units", choices=COMPUTE_UNITS, help="CoreML models only")
    r.add_argument("--save", help="Write annotated video to this .mp4 path")
    r.add_argument("--max-frames", type=int)
    r.add_argument("--no-display", action="store_true", help="Headless (no window)")
    r.add_argument("--events", help="Append alerts to this JSON-lines file")
    r.add_argument("--no-tracking", action="store_true", help="Detection only (Day 1 mode)")
    r.set_defaults(func=_cmd_run)

    sv = sub.add_parser("serve", help="Run the web service: API, live stream, dashboard")
    sv.add_argument("-c", "--config", default="configs/ppe.yaml")
    sv.add_argument("-s", "--source",
                    help="Start analysing this file, URL or webcam index at once "
                         "(default: start idle, choose a source in the dashboard)")
    sv.add_argument("-w", "--weights")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--once", action="store_true", help="Play a video file once, don't loop")
    sv.set_defaults(func=_cmd_serve)

    b = sub.add_parser("benchmark", help="Measure latency across models/devices")
    b.add_argument(
        "-w", "--weights", nargs="+", default=["weights/yolo11n.pt", "weights/yolo26n.pt"]
    )
    b.add_argument("-d", "--devices", nargs="+", default=["cpu", "mps"])
    b.add_argument("-s", "--source", help="Video or image folder (default: bundled image)")
    b.add_argument("--runs", type=int, default=200)
    b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--tag", default="baseline", help="Output file name in benchmarks/")
    b.add_argument(
        "--compute-units", nargs="+", choices=COMPUTE_UNITS, default=list(COMPUTE_UNITS),
        help="CoreML models are benchmarked once per setting",
    )
    b.set_defaults(func=_cmd_benchmark)

    d = sub.add_parser("prepare-data", help="Audit the PPE dataset and build splits")
    d.add_argument("--source", default="data/datasets/construction-ppe-v1/construction-ppe")
    d.add_argument("--source-yaml", default="configs/construction-ppe.yaml")
    d.add_argument("--out", default="data/datasets/ppe5")
    d.add_argument("--report", default="benchmarks/dataset_audit.json")
    d.add_argument("--test-count", type=int, default=120)
    d.add_argument("--seed", type=int, default=42)
    d.set_defaults(func=_cmd_prepare)

    t = sub.add_parser("train", help="Fine-tune on the prepared dataset")
    t.add_argument("--data", default="data/datasets/ppe5/data.yaml")
    t.add_argument("-w", "--weights", default="weights/yolo26n.pt")
    t.add_argument("--name", default="ppe_yolo26n")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--patience", type=int, default=20)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("-d", "--device", choices=["auto", "cpu", "mps"], default="auto")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--fraction", type=float, default=1.0, help="Share of train data to use")
    t.set_defaults(func=_cmd_train)

    e = sub.add_parser("evaluate", help="Per-class metrics on a dataset split")
    e.add_argument("-w", "--weights", default="weights/ppe_yolo26n.pt")
    e.add_argument("--data", default="data/datasets/ppe5/data.yaml")
    e.add_argument("--split", choices=["train", "val", "test"], default="test")
    e.add_argument("-d", "--device", choices=["auto", "cpu", "mps"], default="auto")
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--tag", default="eval_test")
    e.set_defaults(func=_cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
