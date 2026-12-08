"""Quorum planner for replicated reads and writes.

The client carries one small quorum table shared by groups of replica sets, so
the table stays the same size however many replica groups exist.
"""

from __future__ import annotations

import hashlib

HEADER = "RQ1\n"
GROUPS = 4


def _group(name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % GROUPS


def fit(samples):
    """Average the balanced quorum inside each replica group bucket."""
    grouped = {}
    for row in samples:
        replicas = max(1, int(row["n"]))
        grouped.setdefault(_group(str(row["group"])), []).append((replicas + 1) // 2)
    table = {}
    for group, values in grouped.items():
        table[group] = max(1, int(round(sum(values) / float(len(values)))))
    return {"table": table}


def score(model, queries):
    """Return the planned write quorum of each replica bucket."""
    table = model["table"]
    return [table.get(_group(str(row["group"])), 1) for row in queries]


def serialize(model):
    """Encode one quorum per bucket; the length is the memory cost."""
    lines = ["%d:%d" % (group, value) for group, value in sorted(model["table"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the quorums from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "RQ1":
        raise ValueError("bad magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        group, value = line.split(":")
        table[int(group)] = int(value)
    return {"table": table}