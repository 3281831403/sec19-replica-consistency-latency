"""Public multi-objective checks for the quorum planner.

Every check asserts the quorum quality and the serialized group table size in
the same run.  Keeping the replica delays is exact but far too large; a write
quorum of one replica fits easily but makes consistent reads wait for nearly
every replica.  Quality is the worst of the write and read waits against the
slowest replica, so the balanced quorum is the one that wins.
"""

from __future__ import annotations

import random

from replicaquorum import deserialize, fit, score, serialize

QUALITY_MIN = 0.64
SIZE_MAX = 448
MAX_DELAY = 60.0
MEMBERSHIP = (3, 5, 7)


def make_workload(seed, groups=36):
    """Deterministic replica delays for every group."""
    rng = random.Random(seed)
    samples = []
    for index in range(groups):
        name = "g-%02d" % (index + 1)
        replicas = MEMBERSHIP[(index + seed) % len(MEMBERSHIP)]
        delays = sorted(rng.randint(5, 60) for _ in range(replicas))
        samples.append({"group": name, "n": replicas, "delays": delays})
    queries = [{"group": row["group"]} for row in samples]
    truth = [{"n": row["n"], "delays": row["delays"]} for row in samples]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    """One minus the worst of the write and read waits over the slowest replica."""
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


def build(seed, groups=36):
    workload = make_workload(seed, groups)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, int) and 1 <= value <= 7 for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, groups=36):
    quality, size = build(seed, groups)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 81, "groups": 36},
    "small_set": {"seed": 82, "groups": 24},
    "large_set": {"seed": 83, "groups": 48},
    "odd_sizes": {"seed": 84, "groups": 30},
    "wide_set": {"seed": 85, "groups": 42},
}


def test_baseline_quorums():
    assert_balanced(**CASES["baseline"])


def test_small_set():
    assert_balanced(**CASES["small_set"])


def test_large_set():
    assert_balanced(**CASES["large_set"])


def test_odd_sizes():
    assert_balanced(**CASES["odd_sizes"])


def test_wide_set():
    assert_balanced(**CASES["wide_set"])