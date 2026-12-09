"""Generate one MAEC-Sim dataset using the released simulator."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
from importlib.metadata import PackageNotFoundError, version

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Code"))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def check_inputs(folder, normal_count, topic):
    """Prevent the legacy loaders from substituting sample data in a file-based run."""
    users, posts = folder / "user_400.csv", folder / "tweets.csv"
    for path in (users, posts):
        if not path.is_file():
            raise ValueError(f"Missing input file: {path}")
    with users.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        for index in range(normal_count):
            row = next(rows, [])
            if len(row) < 6 or not all(value.strip().isdecimal() for value in row[3:5]):
                raise ValueError(f"{users}, row {index + 1}: expected six fields including numeric follower/following counts.")
    with posts.open(encoding="utf-8", newline="") as stream:
        topics = list(csv.reader(stream))
    if any(len(row) < 6 for row in topics) or topic >= len(topics):
        raise ValueError(f"{posts}: use headerless six-column records and a valid zero-based topic index.")
    return {path.name: file_hash(path) for path in (users, posts)}


def environment():
    packages = {}
    for package in (ROOT / "requirements.txt").read_text().splitlines():
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        memory = None
    return dict(os=platform.platform(), architecture=platform.machine(),
                processor=platform.processor() or None, logical_cpus=os.cpu_count(),
                physical_memory_bytes=memory, python=platform.python_version(),
                packages=packages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory for one run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline", choices=["clean", "full"], default="full")
    parser.add_argument("--degree", choices=["mild", "medium", "severe"], default="medium")
    parser.add_argument("--attackers", nargs=4, type=int, metavar=("S", "T", "F", "E"),
                        help="Explicit counts in the fixed order S, T, F, E")
    parser.add_argument("--intervention", choices=["none", "rumor", "emotion", "rational", "all"],
                        default="none")
    parser.add_argument("--data-dir", type=Path, help="Directory with user_400.csv and tweets.csv")
    parser.add_argument("--topic", type=int, default=1, help="Zero-based topic index")
    parser.add_argument("--backend", choices=["mock", "api"], default="mock")
    parser.add_argument("--model", default="glm-4-air-250414", help="Model ID for API runs")
    parser.add_argument("--analysis", action="store_true", help="Also generate the analysis report and figures")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.topic < 0:
        parser.error("Use a seed in [0, 2**32) and a nonnegative topic index.")
    if args.backend == "api" and args.model.lower() == "mock":
        parser.error("Use a remote model ID with the API backend.")
    if args.backend == "api" and not os.environ.get("ZHIPUAI_API_KEY"):
        parser.error("Set ZHIPUAI_API_KEY in the environment for an API run.")

    import numpy as np
    from config_enhanced import CONFIG
    from run_enhanced import run
    from utils_enhanced import DATA_AND_BASELINE_CODE, get_default_tweets, update_config

    default_mix = DATA_AND_BASELINE_CODE[args.degree][args.baseline]
    counts = list(default_mix[1:]) if args.attackers is None else args.attackers
    if min(counts) < 0 or sum(counts) != sum(default_mix[1:]):
        parser.error(f"The four counts must be nonnegative and total {sum(default_mix[1:])}.")
    out = args.out.resolve()
    if args.data_dir is None:
        if args.topic >= len(get_default_tweets()):
            parser.error("Choose a built-in topic index of 0 or 1, or supply --data-dir.")
        # A fresh output directory keeps the built-in demonstration independent of local files.
        folder = out / "builtin_inputs"
        inputs = {"source": "generated user profiles and built-in example topic"}
    else:
        folder = args.data_dir.resolve()
        try:
            hashes = check_inputs(folder, default_mix[0], args.topic)
        except (ValueError, OSError, csv.Error) as exc:
            parser.error(str(exc))
        inputs = {"source": "user-supplied CSV files", "sha256": hashes}

    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a new output directory: {out}")
    CONFIG["seed"] = args.seed
    CONFIG["simulation_config"].update(degree=args.degree, baseline=args.baseline, attacker_counts=counts)
    CONFIG["simulation_config"]["checkpointing"]["enabled"] = False
    CONFIG["media_config"]["tweet_index"] = args.topic
    CONFIG["LLM_config"].update(API_KEY="", use_mock=args.backend == "mock", model_name=args.model)
    update_config(CONFIG, ["-intervention_type", args.intervention])
    CONFIG["data_path"].update(normal_user=str(folder / "user_400.csv"), tweets=str(folder / "tweets.csv"),
                               record=str(out / "record.json"), analysis_output=str(out / "analysis"),
                               emotion_timeline=str(out / "emotion_timeline.csv"),
                               network_graph=str(out / "network_graph.json"),
                               load_checkpoint=str(out / "checkpoint.pickle"),
                               save_checkpoint=str(out / "checkpoint.pickle"))
    random.seed(args.seed)
    np.random.seed(args.seed)
    info = {"implementation_language": "English", "backend_requested": args.backend, "inputs": inputs, "config": CONFIG,
            "environment": environment(), "status": "started"}
    manifest = out / "run_info.json"
    manifest.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    run(load_checkpoint=False, analyze_results=args.analysis)
    expected = ["record.json", "group_stats.json", "emotion_timeline.csv", "trajectories.json"]
    if args.analysis:
        expected.append("analysis/analysis_report.json")
    missing = [name for name in expected if not (out / name).is_file() or (out / name).stat().st_size == 0]
    if missing:
        raise RuntimeError("Missing simulation outputs: " + ", ".join(missing))
    info["status"] = "complete"
    manifest.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
