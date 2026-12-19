"""Additional checks for the December 18 CS 4100 snapshot.

Run python search_audit.py from the project root. No fetching or model download.
The original experiment and its output files stay unchanged. The boundary check
is a sensitivity test for one family of markets, not a general rule parser.
"""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np

import arb_project as arb

RESULTS = Path(__file__).resolve().parent / "results"
SNAPSHOT = RESULTS / "raw_snapshot_2026-12-18T22-30Z.json"


def grouped_pairs(markets):
    """verify() rejects any cross-asset or cross-minute pair immediately."""
    groups = defaultdict(list)
    for i, m in enumerate(markets):
        groups[m["asset"], m["date"]].append(i)
    for group in groups.values():
        yield from combinations(group, 2)


def tie_direction(a, b, descriptions):
    """The strict predicate implies the upper bracket if a tie goes up."""
    if a["kind"] != "above_on" or b["kind"] != "above_on":
        return 0
    da, db = (descriptions[m["id"]].lower() for m in (a, b))
    strict = "higher than the price specified"
    upper = "higher range bracket"
    if strict in da and upper in db:
        return 1
    if strict in db and upper in da:
        return -1
    return 0


def check_cutoff(markets, k=5):
    """Count queries for which a tie crosses the last available slot."""
    scores = arb.jaccard_sim([m["question"] for m in markets])
    np.fill_diagonal(scores, -np.inf)
    cutoff = np.sort(scores, axis=1)[:, -k]
    ties = np.count_nonzero((scores >= cutoff[:, None]).sum(axis=1) > k)
    candidates = arb.topk_pairs(scores, k)
    graph = arb.build_graph(markets, candidates)
    found, _ = arb.graph_search(markets, graph)
    print(f"Jaccard k={k}: {ties} ties across the cutoff, "
          f"{len(found)} displayed-price flags before closure on this machine")


def compare_snapshot():
    raw = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    descriptions = {str(m["id"]): m.get("description") or "" for m in raw}
    markets = []
    seen = set()
    for row in raw:
        m = arb.parse_market(row)
        if m and m["id"] not in seen and 0 < m["yes_mid"] < 1:
            markets.append(m)
            seen.add(m["id"])

    pairs = list(grouped_pairs(markets))
    check_cutoff(markets)
    full = arb.build_graph(markets)
    grouped = arb.build_graph(markets, pairs)
    assert set(full.edges(data="label")) == set(grouped.edges(data="label"))
    constraints, alternative, labels = [], [], Counter()
    for i, j in pairs:
        a, b = markets[i], markets[j]
        label, direction = arb.verify(a, b)
        if not label:
            continue
        labels[label] += 1
        constraints.append((a, b, label, direction))
        if label == "equiv":
            d = tie_direction(a, b, descriptions)
            if d:
                label, direction = "implies", d
        alternative.append((a, b, label, direction))
    print(len({(m["asset"], m["date"]) for m in markets}), "groups")
    print(f"{len(markets)} markets, {comb(len(markets), 2)} pairs, "
          f"{len(pairs)} grouped candidates, {len(constraints)} links")
    print("Original labels:", dict(labels))
    print("Equivalence pairs changed to implication:",
          sum(x[2] != y[2] for x, y in zip(constraints, alternative)))

    with (RESULTS / "q2_transaction_costs.csv").open(newline="") as handle:
        expected = {(r["price_mode"], float(r["cost_per_position"])):
                    int(r["profitable_portfolios"]) for r in csv.DictReader(handle)}
    for mode in ("mid", "ask"):
        exhaustive, _ = arb.exhaustive_search(markets, mode)
        with (RESULTS / f"opportunities_{mode}.csv").open(newline="") as handle:
            saved = arb.opp_keys(list(csv.DictReader(handle)))
        assert arb.opp_keys(exhaustive) == saved
        print(mode, "cost | original | upper bracket on equality")
        for fee in arb.TX_COSTS:
            found, count = arb.graph_search(markets, grouped, mode, fee)
            assert count == 4 * len(constraints)
            assert len(found) == expected[mode, fee]
            if fee == 0:
                assert arb.opp_keys(found) == saved
            revised = [p for a, b, label, d in alternative
                       for p in arb.evaluate_pair(a, b, label, d, mode, fee)]
            assert arb.opp_keys(revised) <= arb.opp_keys(found)
            if fee == 0:
                assert len(revised) == {"mid": 245, "ask": 6}[mode]
            print(f"{fee:.3f} | {len(found):3} | {len(revised):3}")


if __name__ == "__main__":
    compare_snapshot()
