"""Per-group quorum planner for replicated reads and writes.

Each replica group owns its own membership size (3/5/7 in the shipped
workloads) and its own ordered replica delays.  A single shared bucket
quorum cannot serve groups with different membership sizes: averaging the
majority quorums of 3-, 5- and 7-replica groups and rounding the result
leaves every group on the wrong side of the read/write symmetry point.

This planner therefore keeps one arbitration value **per group name**.  For
every group it enumerates the legal write quorums and evaluates the same
read/write wait balance used by the acceptance score -- the write wait is
the ``q``-th fastest replica and the read wait is the ``n-q+1``-th fastest
-- then keeps the best value, breaking ties toward the symmetric center
quorum ``(n + 1) // 2``.  For odd membership sizes that center quorum is
the unique optimum: it makes the write and read waits hit the same median
order statistic (zero gap) while minimizing the slower wait.

The serialized table is the name-keyed arbitration body.  With the shipped
group names (``g-01`` ... ``g-NN``) each entry is seven bytes at most, so
even the 48-group case stays well under the 448-byte table budget.
"""

from __future__ import annotations

HEADER = "RQ1\n"

# Legal arbitration range enforced by the public acceptance checks.
QUORUM_MIN = 1
QUORUM_MAX = 7

# Latency ceiling used by the acceptance quality formula (seconds-ish units
# in the workload generators); kept here so fit() optimizes the same metric
# that the benchmark and the test suite score.
LATENCY_SCALE = 60.0

# Fallback for a query whose group was never seen at fit time and which
# carries no membership size.  3 is the central legal value and the majority
# quorum of the middle membership size (5 replicas).
DEFAULT_QUORUM = 3


def _clamp_quorum(value):
    """Return ``value`` as a plain int inside the legal arbitration range."""
    return max(QUORUM_MIN, min(QUORUM_MAX, int(value)))


def _center_quorum(replicas):
    """Symmetric majority write quorum ``(n + 1) // 2``.

    With this write quorum the read quorum is ``n - q + 1`` and both waits
    resolve to the same middle order statistic for odd ``n``.
    """
    return _clamp_quorum((max(1, int(replicas)) + 1) // 2)


def _quorum_quality(quorum, replicas, delays):
    """Composite read/write quality of one candidate write quorum.

    Mirrors ``quality_of`` in ``tests/test_public.py`` /
    ``tools/bench.py``: half headroom of the slower side against the
    slowest-replica ceiling, half symmetry between the two waits.
    """
    n = max(1, int(replicas))
    q = max(1, min(n, int(quorum)))
    read_quorum = n - q + 1
    write_wait = float(delays[q - 1])
    read_wait = float(delays[read_quorum - 1])
    slower_wait = max(write_wait, read_wait)
    wait_gap = abs(write_wait - read_wait)
    headroom = max(0.0, 1.0 - slower_wait / LATENCY_SCALE)
    symmetry = max(0.0, 1.0 - wait_gap / LATENCY_SCALE)
    return 0.5 * headroom + 0.5 * symmetry


def _choose_quorum(row):
    """Pick the deterministic best legal write quorum for one sample group."""
    n = max(1, int(row.get("n", 1) or 1))
    delays = row.get("delays")
    center = _center_quorum(n)

    # Without usable delay data the symmetric center quorum is the robust
    # choice and is exactly optimal for the odd membership sizes in scope.
    if not isinstance(delays, (list, tuple)) or len(delays) < n:
        return center

    best_q = center
    best_score = _quorum_quality(best_q, n, delays)
    best_distance = abs(2 * best_q - (n + 1))

    for q in range(1, n + 1):
        score = _quorum_quality(q, n, delays)
        distance = abs(2 * q - (n + 1))
        if score > best_score + 1e-12:
            best_q, best_score, best_distance = q, score, distance
        elif abs(score - best_score) <= 1e-12:
            # Deterministic tie-break: closest to the read/write symmetry
            # point, then the smaller quorum.
            if distance < best_distance or (
                distance == best_distance and q < best_q
            ):
                best_q, best_score, best_distance = q, score, distance

    return _clamp_quorum(best_q)


def fit(samples):
    """Build the arbitration model: one balanced quorum per group name."""
    table = {}
    for row in samples:
        name = str(row["group"])
        table[name] = _choose_quorum(row)
    return {"table": table}


def score(model, queries):
    """Return the planned write quorum for each query, in query order.

    Pure and deterministic: identical model and queries always yield the same
    list of plain ``int`` values in ``[1, 7]``.
    """
    table = model.get("table", {}) if isinstance(model, dict) else {}
    predictions = []
    for row in queries:
        name = str(row["group"]) if isinstance(row, dict) else str(row)
        if isinstance(table, dict) and name in table:
            quorum = table[name]
        elif isinstance(row, dict) and row.get("n") is not None:
            quorum = _center_quorum(row["n"])
        else:
            quorum = DEFAULT_QUORUM
        predictions.append(_clamp_quorum(quorum))
    return predictions


def serialize(model):
    """Encode the name-keyed arbitration table as ASCII bytes.

    One ``<group>:<quorum>`` line per group, sorted by group name so the
    payload is canonical and byte-stable.  The returned length is the
    table delivery/residency cost measured against the 448-byte budget.
    """
    table = model.get("table", {}) if isinstance(model, dict) else {}
    lines = [
        "%s:%d" % (name, _clamp_quorum(value))
        for name, value in sorted(table.items(), key=lambda item: str(item[0]))
    ]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the arbitration model from :func:`serialize` bytes."""
    text = bytes(data).decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != HEADER.rstrip("\n"):
        raise ValueError("bad arbitration table magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        key, raw_value = line.split(":", 1)
        table[key] = int(raw_value)
    return {"table": table}
