"""Benchmark the current quorum plan at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from replicaquorum import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.64
SIZE_MAX = 448
MAX_DELAY = 60.0
MEMBERSHIP = (3, 5, 7)


def make_workload(scale):
    groups = 12 if scale == "small" else 40
    rng = random.Random(20261119)
    samples = []
    for index in range(groups):
        name = "g-%02d" % (index + 1)
        replicas = 3 if scale == "small" else MEMBERSHIP[index % len(MEMBERSHIP)]
        delays = sorted(rng.randint(5, 60) for _ in range(replicas))
        samples.append({"group": name, "n": replicas, "delays": delays})
    queries = [{"group": row["group"]} for row in samples]
    truth = [{"n": row["n"], "delays": row["delays"]} for row in samples]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    scores = []
    for pred, real in zip(preds, truth):
        replicas = real["n"]
        delays = real["delays"]
        quorum = max(1, min(replicas, int(pred)))
        read_quorum = replicas - quorum + 1
        write_wait = delays[quorum - 1]
        read_wait = delays[read_quorum - 1]
        worst = max(write_wait, read_wait)
        gap = abs(write_wait - read_wait)
        scores.append(0.5 * max(0.0, 1.0 - worst / MAX_DELAY) + 0.5 * max(0.0, 1.0 - gap / MAX_DELAY))
    return sum(scores) / len(scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description="quorum plan benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s groups=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())