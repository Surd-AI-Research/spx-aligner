"""Recompute published scores and timing statistics from anonymous counts."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def scores():
    records = defaultdict(dict)
    fields = "segments units hits missing over1s drift endpoints20".split()
    for r in read("counts.csv"):
        group = records[r["system"]]
        index = int(r["recording"])
        if index in group:
            raise ValueError("Duplicate recording")
        group[index] = [int(r[k]) for k in fields]
    draws = np.random.default_rng(58084).multinomial(391, np.ones(391) / 391, size=4000)
    boot, rates = {}, {}
    table = read("../spx-align-bench.csv")
    if set(records) != {r["Configuration"] for r in table}:
        raise ValueError("System list mismatch")
    for row in table:
        name = row["Configuration"]
        group = records[name]
        if set(group) != set(range(391)):
            raise ValueError(name)
        a = np.array([group[i] for i in range(391)])
        segments, units, hits, missing, over, drift, matched = a.sum(axis=0)
        if (segments, units) != (6883, 320991):
            raise ValueError(name)
        boot[name] = draws @ a[:, 2] / (draws @ a[:, 1]) * 100
        rates[name] = hits * 100 / units
        ci = "–".join(f"{x:.2f}" for x in np.percentile(boot[name], [2.5, 97.5]))
        values = {
            "Hit rate at 80 ms (%)": f"{rates[name]:.2f}",
            "95% CI": ci,
            "F1 at 20 ms": f"{100 * matched / (2 * units - missing):.2f}",
            "Hits": str(hits),
            "Missing units": str(missing),
            "Units over 1 s": str(over),
            "Drifted segments": str(drift),
        }
        for key, value in values.items():
            if value != row[key]:
                raise ValueError((name, key, value, row[key]))
        print(name, *values.values())
    for a, b in [("Balanced", "Fast"), ("Pro", "Fast"), ("Pro", "Balanced")]:
        x, y = "SPX " + a, "SPX " + b
        bounds = np.percentile(boot[x] - boot[y], [2.5, 97.5])
        print(a, "minus", b, round(rates[x] - rates[y], 3), bounds.round(3))


def speed():
    clips = read("cohort.csv")
    seconds = sum(int(r["samples"]) for r in clips) / 16000
    groups = defaultdict(list)
    for r in read("timings.csv"):
        groups[r["quality"], int(r["batch"])].append(r)
    if len(clips) != 96 or set(groups) != {
        (m, b) for m in ("fast", "balanced", "pro") for b in (1, 8)
    }:
        raise ValueError("Incomplete benchmark")
    print("preset batch realtime_x p50_ms p95_ms peak_GiB")
    for (mode, batch), rows in groups.items():
        seen = [(int(r["pass_id"]), int(r["request_id"])) for r in rows]
        if sorted(seen) != [(i, k) for i in range(6) for k in range(96 // batch)]:
            raise ValueError("Incomplete or repeated request")
        ns = np.array([int(r["elapsed_ns"]) for r in rows])
        totals = np.bincount([x[0] for x in seen], weights=ns)
        speed_x = np.median(seconds * 1e9 / totals)
        peak = max(int(r["peak_bytes"]) for r in rows) / 2**30
        print(
            mode,
            batch,
            f"{speed_x:.2f}",
            *np.percentile(ns / 1e6, [50, 95]).round(2),
            f"{peak:.2f}",
        )


def end_to_end():
    groups = defaultdict(dict)
    for row in read("end-to-end.csv"):
        key = tuple(
            row[k] for k in ("machine", "profile", "clips", "order", "batch", "workers")
        )
        rep = int(row["rep"])
        if rep in groups[key]:
            raise ValueError(f"Duplicate end-to-end run for {key}")
        groups[key][rep] = float(row["seconds"]) / float(row["elapsed"])
    if len(groups) != 12:
        raise ValueError("Incomplete end-to-end benchmark")
    print("machine preset clips order batch workers median_realtime_x")
    for key, runs in groups.items():
        if set(runs) != ({0} if key[0] == "4080S" else {0, 1}):
            raise ValueError(f"Incomplete run set for {key}")
        print(*key, f"{np.median(list(runs.values())):.2f}")


if __name__ == "__main__":
    scores()
    speed()
    end_to_end()
