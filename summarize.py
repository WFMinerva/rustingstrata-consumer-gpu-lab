"""Recompute the report from public CSVs. No models or dependencies required."""

import csv
import json
from math import comb
from pathlib import Path
from statistics import linear_regression, mean, median

ROOT = Path(__file__).resolve().parent / "results"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def analyze():
    runs = {r["run"]: r for r in read("runs")}
    req = {k: {} for k in runs}
    for r in read("requests"):
        assert r["case"] not in req[r["run"]]
        req[r["run"]][r["case"]] = r
    for k, r in runs.items():
        assert len(req[k]) == 1 + int(r["count"])
        assert sum(int(x["passed"]) for c, x in req[k].items() if c != "warm") == int(
            r["passed"]
        )

    def group(g):
        return [k for k, v in runs.items() if v["group"] == g]

    def pairs(g, x, y):
        out = []
        for case in req[x[0]]:
            if case == "warm":
                continue
            a, b = [[float(req[k][case]["first_s"]) for k in keys] for keys in [x, y]]
            assert all(req[j][case]["cached"] == "0" for j in x + y)
            out.append(
                dict(
                    tokens=int(req[x[0]][case]["prompt"]),
                    unset=mean(a),
                    auto=mean(b),
                    saved=mean(a) - mean(b),
                    percent=100 * (1 - mean(b) / mean(a)),
                    deltas=[u - v for u, v in zip(a, b)],
                    median_delta=median(u - v for u, v in zip(a, b)),
                    hits=sum(int(req[k][case]["passed"]) for k in x + y),
                )
            )
        return out

    curves = {}
    for g in ["curve", "stock", "turbo"]:
        ids = [i for i in group(g) if runs[i]["version"] == "1.8.8"]
        x, y = [[i for i in ids if runs[i]["auto"] == a] for a in ["0", "1"]]
        assert len(x) == len(y) == (4 if g == "curve" else 1)
        curves[g] = pairs(g, x, y)
    tail = {}
    for k in group("curve"):
        rows = [r for r in read("tail") if r["run"] == k]
        pos = [int(r["position"]) for r in rows]
        seconds = [i / float(r["cumulative_tps"]) for i, r in zip(pos, rows)]
        tail[k] = linear_regression(seconds, pos).slope
    rows = read("vision")
    vs = {}
    for row in rows:
        k = row["run"]
        v = runs[k]["version"]
        assert v not in vs.setdefault(row["case"], {})
        vs[row["case"]][v] = int(row["passed"])
        assert row["passed"] == req[k][row["case"]]["passed"]
    assert len(vs) == 112 and all(len(r) == 2 for r in vs.values())
    vision = {}
    for task in ["locate", "code", "all"]:
        matching = [r for c, r in vs.items() if c.startswith(task) or task == "all"]
        both = sum(min(r.values()) for r in matching)
        old, new = [sum(r[v] for r in matching) for v in ["1.8.7", "1.8.8"]]
        loss, gain = old - both, new - both
        n = loss + gain
        p = min(1.0, 2 * sum(comb(n, i) for i in range(min(loss, gain) + 1)) / 2**n)
        vision[task] = dict(
            n=len(matching),
            old=old,
            new=new,
            both=both,
            gain=gain,
            loss=loss,
            neither=len(matching) - both - n,
            exact_p=p,
        )
    for v in ("1.8.7", "1.8.8"):
        sub = [r for r in rows if runs[r["run"]]["version"] == v]
        vision[v] = dict(
            seconds=sum(float(r["seconds"]) for r in sub),
            tokens=sum(int(r["tokens"]) for r in sub),
            ordinal_pass=sum(int(r["ordinal_pass"]) for r in sub),
            capped=sum(r["finish"] == "length" for r in sub),
            median=median(float(r["seconds"]) for r in sub),
        )
    fixed = group("fixed")
    fingerprints = {}

    def measured(k):
        return {c: r for c, r in req[k].items() if c != "warm"}

    for attr in ("visible_sha256", "reasoning_sha256"):
        by_run = [[v[attr] for v in measured(k).values()] for k in fixed]
        assert all(all(x) for x in by_run)
        fingerprints[attr] = [
            [sum(l != r for l, r in zip(a, b)) for b in by_run] for a in by_run
        ]
    split = {}
    parity = group("parity")
    parity_checks = {}
    for attr in ("visible_sha256", "reasoning_sha256"):
        parity_checks[attr] = {
            c: len(set(req[k][c][attr] for k in parity)) for c in measured(parity[0])
        }
    for k in group("split"):
        data = measured(k)
        records = [r for r in read("energy") if r["run"] == k and r["case"] != "warm"]
        assert len(records) == len(data)
        split[runs[k]["split"]] = dict(
            first=sum(float(r["first_s"]) for r in data.values()),
            seconds=sum(float(r["total_s"]) for r in data.values()),
            outputs=sum(int(r["output"]) for r in data.values()),
            decode=sum(int(r["output"]) for r in data.values())
            / sum(int(r["output"]) / float(r["decode_tps"]) for r in data.values()),
            wh=sum(float(r["wh0"]) + float(r["wh1"]) for r in records),
        )
    cache = {}
    for k in group("cache0") + group("cache1"):
        sub = [r for c, r in req[k].items() if c in ("turn2", "turn5", "turn8")]
        cache[k] = dict(
            first=[float(r["first_s"]) for r in sub],
            cached=[int(r["cached"]) for r in sub],
            median=median(float(r["first_s"]) for r in sub),
        )
    return dict(
        **curves,
        tail=tail,
        vision=vision,
        fixed_order=fixed,
        fingerprints=fingerprints,
        split=split,
        cache=cache,
        parity_distinct=parity_checks,
    )


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
