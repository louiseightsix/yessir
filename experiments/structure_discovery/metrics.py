"""Post-hoc clustering evaluation metrics and within-group rank helpers.

All metrics are permutation-invariant with respect to cluster ids and use only
the Python standard library.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence


def _validate_label_pair(true_labels: Sequence[int], pred_labels: Sequence[int]) -> int:
    n = len(true_labels)
    if n == 0:
        raise ValueError("label sequences must be non-empty")
    if len(pred_labels) != n:
        raise ValueError(
            f"true_labels length ({n}) != pred_labels length ({len(pred_labels)})"
        )
    return n


def contingency_counts(
    true_labels: Sequence[int], pred_labels: Sequence[int]
) -> tuple[dict[tuple[int, int], int], Counter[int], Counter[int]]:
    """Return `(joint_counts, true_counts, pred_counts)` for paired label sequences."""
    _validate_label_pair(true_labels, pred_labels)
    joint: Counter[tuple[int, int]] = Counter(
        zip(true_labels, pred_labels, strict=True)
    )
    true_counts: Counter[int] = Counter(true_labels)
    pred_counts: Counter[int] = Counter(pred_labels)
    return dict(joint), true_counts, pred_counts


def _comb2(k: int) -> float:
    return k * (k - 1) / 2.0


def adjusted_rand_index(
    true_labels: Sequence[int], pred_labels: Sequence[int]
) -> float:
    """Compute the Hubert–Arabie Adjusted Rand Index (`1.0` = identical up to relabelling)."""
    n = _validate_label_pair(true_labels, pred_labels)
    if n == 1:
        return 1.0

    joint, true_counts, pred_counts = contingency_counts(true_labels, pred_labels)
    sum_comb_ij = sum(_comb2(c) for c in joint.values())
    sum_comb_a = sum(_comb2(c) for c in true_counts.values())
    sum_comb_b = sum(_comb2(c) for c in pred_counts.values())
    total_comb = _comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if denom == 0.0:
        return 1.0 if sum_comb_ij == max_index else 0.0
    return (sum_comb_ij - expected) / denom


def _entropy(counts: Counter[int], n: int) -> float:
    return -sum((c / n) * math.log(c / n) for c in counts.values() if c > 0)


def v_measure(
    true_labels: Sequence[int], pred_labels: Sequence[int]
) -> tuple[float, float, float]:
    """Compute `(homogeneity, completeness, v_measure)` in `[0.0, 1.0]`.

    - `homogeneity`: `1.0` when every predicted cluster contains only a single true group.
    - `completeness`: `1.0` when every true group is placed into a single predicted cluster.
    - `v_measure`: harmonic mean of homogeneity and completeness.
    """
    n = _validate_label_pair(true_labels, pred_labels)
    joint, true_counts, pred_counts = contingency_counts(true_labels, pred_labels)

    h_true = _entropy(true_counts, n)
    h_pred = _entropy(pred_counts, n)

    h_true_given_pred = -sum(
        (c / n) * math.log(c / pred_counts[k]) for (_, k), c in joint.items() if c > 0
    )
    h_pred_given_true = -sum(
        (c / n) * math.log(c / true_counts[t]) for (t, _), c in joint.items() if c > 0
    )

    homogeneity = (
        1.0 if h_true == 0.0 else min(1.0, max(0.0, 1.0 - h_true_given_pred / h_true))
    )
    completeness = (
        1.0 if h_pred == 0.0 else min(1.0, max(0.0, 1.0 - h_pred_given_true / h_pred))
    )
    if homogeneity + completeness == 0.0:
        v = 0.0
    else:
        v = 2.0 * homogeneity * completeness / (homogeneity + completeness)
    return homogeneity, completeness, v


def leaf_purity(true_labels: Sequence[int], pred_labels: Sequence[int]) -> float:
    """Token-weighted average majority-class fraction across predicted clusters."""
    n = _validate_label_pair(true_labels, pred_labels)
    joint, _, _ = contingency_counts(true_labels, pred_labels)
    max_per_pred: dict[int, int] = defaultdict(int)
    for (_, pred_id), count in joint.items():
        max_per_pred[pred_id] = max(max_per_pred[pred_id], count)
    return sum(max_per_pred.values()) / n


def within_group_ranks(labels: Sequence[int]) -> tuple[int, ...]:
    """Compute cumulative within-group rank `count_{j < t}(labels[j] == labels[t])`."""
    seen: Counter[int] = Counter()
    ranks: list[int] = []
    for label in labels:
        ranks.append(seen[label])
        seen[label] += 1
    return tuple(ranks)


def contiguous_run_ids_and_ranks(
    labels: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Segment `labels` into contiguous runs, returning `(run_ids, run_ranks)`.

    Starts at `run_id = 0, rank = 0` for position `0`; whenever `labels[t] != labels[t - 1]`,
    increments `run_id` and resets `rank = 0`, otherwise keeps `run_id` and increments `rank`.
    """
    if not labels:
        return (), ()
    run_ids: list[int] = [0]
    run_ranks: list[int] = [0]
    curr_run = 0
    curr_rank = 0
    for idx in range(1, len(labels)):
        if labels[idx] == labels[idx - 1]:
            curr_rank += 1
        else:
            curr_run += 1
            curr_rank = 0
        run_ids.append(curr_run)
        run_ranks.append(curr_rank)
    return tuple(run_ids), tuple(run_ranks)


def delimiter_scoped_positions(
    labels: Sequence[int],
    delimiter_labels: Collection[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Scope `labels` by low-entropy `delimiter_labels`, returning `(chunk_ids, within_group_positions)`.

    `chunk_id` starts at `0` and increments by `1` at every position whose label is in
    `delimiter_labels`. Within each `(chunk_id, label)` pair, tokens are indexed
    `0, 1, 2, ...` in original sequence order—squashing both contiguous and sparse
    interleaved occurrences cleanly.
    """
    if not labels:
        return (), ()
    delims = set(delimiter_labels)
    chunk_ids: list[int] = []
    positions: list[int] = []
    seen: Counter[tuple[int, int]] = Counter()
    curr_chunk = 0
    for label in labels:
        if label in delims:
            curr_chunk += 1
        chunk_ids.append(curr_chunk)
        key = (curr_chunk, label)
        positions.append(seen[key])
        seen[key] += 1
    return tuple(chunk_ids), tuple(positions)


def format_cluster_table(
    true_labels: Sequence[int],
    pred_labels: Sequence[int],
    true_names: Sequence[str],
) -> str:
    """Format a human-readable summary of each predicted cluster's composition."""
    _validate_label_pair(true_labels, pred_labels)
    joint, _, pred_counts = contingency_counts(true_labels, pred_labels)
    by_pred: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (true_id, pred_id), count in joint.items():
        by_pred[pred_id].append((true_id, count))

    lines: list[str] = []
    for pred_id in sorted(pred_counts):
        total = pred_counts[pred_id]
        members = sorted(by_pred[pred_id], key=lambda item: (-item[1], item[0]))
        purity = members[0][1] / total
        breakdown = ", ".join(
            f"{true_names[true_id]}={count}" for true_id, count in members
        )
        lines.append(f"cluster {pred_id} (n={total}, purity={purity:.1%}): {breakdown}")
    return "\n".join(lines)
