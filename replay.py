"""Print a local run plan, export synthetic requests or benchmark a local server.

Provide your own verified server and weights. No downloads or remote destinations.
EvalScope raw outputs are local, never part of the shareable results.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import pickle
import sqlite3
from pathlib import Path

from workloads import make, ordinal_score, score

GROUPS = (
    "curve",
    "stock",
    "turbo",
    "split",
    "fixed",
    "grid0",
    "grid1",
    "grid2",
    "grid3",
    "cache0",
    "cache1",
    "parity",
)


def flags(args):
    fixed = args.group in ("fixed", "parity")
    split = args.split or "75,25"
    if args.auto and args.group not in ("curve", "stock", "turbo"):
        raise ValueError("auto is for the long-context comparison")
    if args.ple and not fixed:
        raise ValueError("use fixed for the controlled PLE experiment")
    if args.group != "split" and split != "75,25":
        raise ValueError("use split to vary placement")
    opts = [
        "serve",
        "--model",
        "MODEL.gguf",
        "--alias",
        "heretic-35b-local",
        "--addr",
        f"127.0.0.1:{args.port}",
        "--gpu",
        "--backend",
        "cuda",
        "--ctx",
        "131072",
        "--device",
        "0,1",
        "--parallel",
        "1",
        "--threads",
        "4",
        "--chunk",
        "1792",
        "--short",
        "32",
        "--mtp",
        str(int(not fixed)),
        "--force-sampling",
        "--reasoning-effort",
        "low",
        "--max-tokens",
        "16384",
        "--cache-ram",
        "0",
        "--auto-unload",
        "600",
        "--split",
        split,
        "--k",
        "turbo4" if args.group == "turbo" else "q8",
        "--v",
        "turbo4" if args.group == "turbo" else "q4",
        "--temp",
        "0" if fixed else "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0",
        "--seed",
        "42",
        "--no-webui",
        "--mmproj",
        "VISION.gguf",
    ]
    if fixed:
        opts.insert(-2, "--fixed-experts")
    env = {
        "STRATA_CUDA_WAIT": "spin",
        "STRATA_CUDA_QSA_GATHER": "auto" if args.auto else None,
        "STRATA_CUDA_QSA_GATHER_FACTOR": None,
        "STRATA_PLE_TILE": "1024" if args.ple else None,
    }
    return env, opts


class Plain(pickle.Unpickler):
    """EvalScope 1.15 stores SSE chunks as a list. Refuse imported objects."""

    def find_class(self, *args):
        raise ValueError("object loading refused")


def unpack(encoded):
    chunks = Plain(io.BytesIO(base64.b64decode(encoded))).load()
    text, reason, finish, timings = [], [], None, {}
    for part in chunks:
        if isinstance(part, str):
            part = part.removeprefix("data: ").strip()
            if part in ("", "[DONE]"):
                continue
            part = json.loads(part)
        if not isinstance(part, dict):
            raise ValueError("unexpected chunk")
        timings = part.get("timings") or timings
        for choice in part.get("choices", []):
            delta = choice.get("delta", choice.get("message", {}))
            text.append(delta.get("content") or "")
            reason.append(
                delta.get("reasoning_content") or delta.get("reasoning") or ""
            )
            finish = choice.get("finish_reason") or finish
    return "".join(text).strip(), "".join(reason).strip(), finish, timings


def extract(db, items, power_file=None):
    if power_file:
        from power import integrate

        with Path(power_file).open(encoding="ascii") as f:
            rows = csv.reader(f)
            next(rows)
            samples = [list(map(float, r)) for r in rows]
    # Only call on a database produced in this run, never on a third-party database.
    conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        recs = conn.execute("SELECT * FROM result ORDER BY start_time").fetchall()
    finally:
        conn.close()
    if len(recs) != len(items):
        raise RuntimeError(f"received {len(recs)}/{len(items)} rows")
    for (tag, expected), r in zip(items, recs):
        row = json.loads(r["request"])
        if not r["success"] or not all(row.get(k) == v for k, v in expected.items()):
            raise ValueError("request failure, reordering or unexpected payload")
        msg, thought, finish, t = unpack(r["response_messages"])
        tokens = t.get("predicted_n", r["completion_tokens"])
        extra = {}
        if power_file:
            wh, gap = integrate(
                samples, r["start_time"], r["start_time"] + r["latency"]
            )
            extra.update(wh0=wh[0], wh1=wh[1], max_gap_s=gap)
        if not all(k in t for k in ["prompt_n", "cache_n", "predicted_n"]):
            raise ValueError("missing server timings")
        yield dict(
            **extra,
            case=tag["name"],
            first_s=r["first_chunk_latency"],
            total_s=r["latency"],
            prompt=t["prompt_n"] + t["cache_n"],
            cached=t["cache_n"],
            output=tokens,
            finish=finish,
            passed=int(score(tag, msg, finish, tokens)),
            ordinal_pass=int(ordinal_score(tag, msg, finish, tokens)),
            prefill_tps=t.get("prompt_per_second"),
            decode_tps=t.get("predicted_per_second"),
            visible_sha256=hashlib.sha256(msg.encode()).hexdigest(),
            reasoning_sha256=hashlib.sha256(thought.encode()).hexdigest(),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--ple", action="store_true")
    ap.add_argument("--split", choices=["75,25", "80,20", "85,15", "92,8"])
    ap.add_argument("--port", type=int, default=18983)
    ap.add_argument(
        "--out", type=Path, help="new folder for synthetic data and local evidence"
    )
    ap.add_argument(
        "--run", action="store_true", help="send prompts to a running loopback server"
    )
    ap.add_argument(
        "--power", type=Path, help="optional active power.py CSV on this PC"
    )
    a = ap.parse_args()
    if not 1024 <= a.port <= 65535:
        ap.error("invalid port")
    env, options = flags(a)
    items = make(a.group)
    spec = dict(group=a.group, requests=len(items), environment=env, argv=options)
    print(json.dumps(spec, ensure_ascii=False, indent=2))
    if a.out is None:
        if a.run:
            ap.error("--run requires --out")
        return
    root = a.out.resolve()
    root.mkdir(exist_ok=False, parents=True)
    (root / "plan.json").write_text(json.dumps(spec, indent=2), encoding="utf8")
    for name, index in [("prompts", 1), ("answers", 0)]:
        with (root / (name + ".jsonl")).open("xb") as stream:
            for v in items:
                stream.write((json.dumps(v[index], ensure_ascii=False) + "\n").encode())
    if not a.run:
        return
    key = os.environ.pop("STRATA_API_KEY", "")
    if not key:
        raise SystemExit("set the same disposable STRATA_API_KEY as your local server")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        MODELSCOPE_OFFLINE="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        DO_NOT_TRACK="1",
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
    )
    import importlib.metadata as md

    if md.version("evalscope") != "1.15.0":
        raise RuntimeError("expected evalscope==1.15.0")
    from evalscope.perf.arguments import Arguments
    from evalscope.perf.main import run_perf_benchmark

    run_perf_benchmark(
        Arguments(
            model="heretic-35b-local",
            url=f"http://127.0.0.1:{a.port}/v1/chat/completions",
            api="openai",
            parallel=[1],
            number=[len(items)],
            warmup_num=0,
            seed=42,
            api_key=key,
            dataset="line_by_line",
            dataset_path=str(root / "prompts.jsonl"),
            stream=True,
            connect_timeout=3,
            read_timeout=420,
            total_timeout=460,
            max_tokens=items[0][1]["max_tokens"],
            no_test_connection=True,
            outputs_dir=str(root / "outputs"),
            log_every_n_query=1,
        )
    )
    (db,) = root.glob("outputs/*/*/parallel_1_number_*/benchmark_data.db")
    rows = list(extract(db, items, a.power))
    with (root / "metrics.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Measured", len(rows) - 1, "passed", sum(r["passed"] for r in rows[1:]))


if __name__ == "__main__":
    main()
