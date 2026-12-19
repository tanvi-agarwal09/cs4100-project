"""
Semantic Market Linking and Graph-Based Arbitrage Detection in Prediction Markets
CS 4100 Final Project, Fall 2026. Arielle Bello and Tanvi Agarwal.

WHAT THIS CODE DOES
Polymarket sells YES/NO contracts that pay $1 if correct. Some markets are logically linked
("BTC above $110k" implies "BTC above $100k"), so their prices should be consistent. If they
are not, buying one position in each market can guarantee a profit. This script:
  1. downloads open crypto price markets from Polymarket,
  2. parses each question into asset, kind, strike and settlement time,
  3. labels related pairs with simple logic rules (implies / mutually exclusive / equivalent),
  4. searches for guaranteed-profit pairs, checking every pair vs. only linked pairs (graph),
  5. tests how transaction costs and real (ask) prices change the results,
  6. compares keyword matching and sentence embeddings for finding related pairs,
  7. saves all tables, numbers and figures to results/.

SETUP (Python 3.10 or newer)
    pip install -r requirements.txt
The first run downloads the all-MiniLM-L6-v2 embedding model from Hugging Face.

HOW TO RUN
    python arb_project.py --fetch                  # new Polymarket snapshot + all experiments
    python arb_project.py --data results/raw_snapshot_2026-12-18T22-30Z.json   # rerun our snapshot
    python arb_project.py                          # synthetic tests and scaling only (no internet)

A full run takes under a minute. Outputs go to results/ (summary.json, CSV tables, PNG figures).
"""
import argparse, itertools, json, math, os, re, statistics, time
from collections import Counter
from datetime import datetime, timezone

import networkx as nx
import numpy as np
import pandas as pd

OUT = "results"
os.makedirs(OUT, exist_ok=True)
TX_COSTS = [0.0, 0.005, 0.01, 0.02, 0.05]   # fixed cost per position, in dollars
K_VALUES = [1, 3, 5, 10, 20]               # neighbours retrieved per market
SUMMARY = {}                               # everything here ends up in results/summary.json


def time_it(fn, *args, reps=3, **kwargs):
    """Run fn several times and return (its result, median runtime in ms)."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return result, round(1000 * statistics.median(times), 2)


# DATA COLLECTION
# Download open crypto markets from Polymarket and save a raw copy so the run can be repeated.
GAMMA = "https://gamma-api.polymarket.com"
EVENTS_ENDPOINT = f"{GAMMA}/events?tag_slug=crypto&active=true&closed=false"
MARKETS_ENDPOINT = f"{GAMMA}/markets?active=true&closed=false"


def fetch_polymarket(max_pages=20):
    """Pull open crypto markets. Uses the crypto events tag first; falls back to scanning all markets."""
    import requests
    markets = []
    for page in range(max_pages):
        r = requests.get(f"{GAMMA}/events", params={"tag_slug": "crypto", "active": "true", "closed": "false",
                                                    "limit": 100, "offset": 100 * page}, timeout=30)
        r.raise_for_status()
        events = r.json()
        if not events:
            break
        for ev in events:
            for m in ev.get("markets", []):
                m["_event_title"] = ev.get("title", "")  # kept so reach/dip markets can be grouped by event
                markets.append(m)
    endpoint = EVENTS_ENDPOINT
    if len(markets) < 20:  # fallback if the tag returns almost nothing
        markets = []
        for page in range(max_pages):
            r = requests.get(f"{GAMMA}/markets", params={"active": "true", "closed": "false",
                                                         "limit": 500, "offset": 500 * page}, timeout=30)
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            markets.extend(batch)
        endpoint = MARKETS_ENDPOINT
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%MZ")
    path = f"{OUT}/raw_snapshot_{stamp}.json"
    with open(path, "w") as f:
        json.dump(markets, f)
    SUMMARY["data_collection"] = {"endpoint": endpoint, "collected_at_utc": stamp,
                                  "raw_markets": len(markets), "snapshot_file": path}
    return markets


def load_raw(path):
    """Load a saved snapshot. Recovers the collection time from the file name when possible."""
    if path.endswith(".csv"):
        data = pd.read_csv(path).to_dict("records")
    else:
        with open(path) as f:
            data = json.load(f)
    stamp = re.search(r"raw_snapshot_(.+)\.json$", path)
    endpoint = EVENTS_ENDPOINT if any("_event_title" in m for m in data[:50]) else "unknown"
    SUMMARY["data_collection"] = {"endpoint": endpoint, "collected_at_utc": stamp.group(1) if stamp else "unknown",
                                  "raw_markets": len(data), "snapshot_file": path}
    return data


def _float(x):
    """Convert x to a float. Returns None for missing, non-numeric, NaN or infinite values."""
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# PARSING
# Turn each question ("Will Bitcoin be above $100k on Dec 31?") into asset, kind, strike and date.
ASSETS = {"bitcoin": "BTC", "btc": "BTC", "ethereum": "ETH", "eth": "ETH", "solana": "SOL",
          "sol": "SOL", "xrp": "XRP", "dogecoin": "DOGE", "doge": "DOGE"}
DROPPED = Counter()  # why each raw market was filtered out (reported in summary.json)


def _drop(reason):
    """Count one filtered-out market under the given reason, then return None (so parse_market can 'return _drop(...)')."""
    DROPPED[reason] += 1
    return None


def parse_prices_in_text(text):
    """All dollar amounts in the text, e.g. '$100k' -> 100000, '$1,250.50' -> 1250.5."""
    vals = []
    for num, suf in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?([kKmM])?\b", text):
        v = float(num.replace(",", ""))
        v *= {"k": 1e3, "m": 1e6}.get(suf.lower(), 1) if suf else 1
        vals.append(v)
    if not vals:  # numbers with thousands separators and no "$", e.g. "Bitcoin above 100,000 on ..."
        vals = [float(n.replace(",", "")) for n in re.findall(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", text)]
    # "$100k-102k": the second number inherits the k suffix
    rng = re.search(r"\$?\s?(\d[\d,.]*)\s?([kK])?\s?(?:-|to|and)\s?\$?\s?(\d[\d,.]*)\s?([kK])\b", text)
    if rng and len(vals) < 2:
        a, b = float(rng.group(1).replace(",", "")), float(rng.group(3).replace(",", ""))
        vals = [a * 1e3, b * 1e3]
    return vals


def parse_market(m):
    """Return a structured dict, or None if the market is not a supported crypto threshold market.

    kind is one of:
      above_on / below_on : price closes above / below a strike at the settlement time
      reach / dip         : price touches a strike (upwards / downwards) during a window
      between             : price closes inside the bucket [lo, hi]
    """
    q = str(m.get("question", ""))
    extra = str(m.get("groupItemTitle", "") or "")
    text = f"{q} {extra}"
    low = text.lower()
    if "up or down" in low:
        return _drop("15-minute / hourly up-or-down market (excluded by design)")
    asset = next((ASSETS[w] for w in re.findall(r"[a-z]+", low) if w in ASSETS), None)
    if asset is None:
        return _drop("no supported asset (BTC, ETH, SOL, XRP, DOGE)")
    prices = parse_prices_in_text(text)
    if not prices:
        return _drop("no price threshold in question")

    if "between" in low or (len(prices) >= 2 and re.search(r"\d\s?[kK]?\s?-\s?\$?\d", text)):
        if len(prices) < 2:
            return _drop("question wording not a supported threshold type")
        kind, lo, hi = "between", min(prices[:2]), max(prices[:2])
    elif re.search(r"\b(dip|fall|drop|below|less than|under)\b|↓", low) and not re.search(r"\b(on|at)\b.*\b(below|less than|under)\b", low):
        kind = "dip" if re.search(r"\b(dip|fall|drop)\b|↓", low) else "below_on"
        lo = hi = prices[0]
    elif re.search(r"\b(below|less than|under)\b", low):
        kind, lo, hi = "below_on", prices[0], prices[0]
    elif re.search(r"\b(reach|hit|high)\b|↑", low):
        kind, lo, hi = "reach", prices[0], prices[0]
    elif re.search(r"\b(above|greater than|over|higher than)\b", low):
        kind, lo, hi = "above_on", prices[0], prices[0]
    else:
        return _drop("question wording not a supported threshold type")

    # Prices: displayed outcome prices ("mid") and executable best asks.
    op = m.get("outcomePrices")
    if isinstance(op, str):
        try:
            op = json.loads(op)
        except json.JSONDecodeError:
            op = None
    yes_mid = _float(op[0]) if op else _float(m.get("yes_price"))
    no_mid = _float(op[1]) if op and len(op) > 1 else _float(m.get("no_price"))
    if yes_mid is not None and no_mid is None:
        no_mid = 1 - yes_mid
    best_ask = _float(m.get("bestAsk", m.get("best_ask")))
    best_bid = _float(m.get("bestBid", m.get("best_bid")))
    end = str(m.get("endDate", m.get("end_date", "")) or "")[:16]  # date + time: same settlement moment required
    if yes_mid is None or not end:
        return _drop("missing price or settlement time")
    return {"id": str(m.get("id", m.get("slug", q)))[:80], "question": q.strip(), "asset": asset, "kind": kind,
            "lo": lo, "hi": hi, "date": end, "yes_mid": yes_mid, "no_mid": no_mid,
            # buying NO at the ask is the same as selling YES at the bid, so NO ask = 1 - YES bid
            "yes_ask": best_ask, "no_ask": (1 - best_bid) if best_bid is not None else None,
            "group": str(m.get("_event_title", "") or ""),
            "volume": _float(m.get("volume")), "liquidity": _float(m.get("liquidity"))}


def build_dataset(raw):
    """Parse every raw market, drop duplicates and already-settled markets, and save the clean table.

    Input: list of raw market dicts from the API.  Returns: pandas DataFrame, one row per kept market
    (also written to results/markets_clean.csv)."""
    rows, seen = [], set()
    for m in raw:
        p = parse_market(m)
        if p is None:
            continue
        if p["id"] in seen:
            _drop("duplicate market id")
        elif not 0 < p["yes_mid"] < 1:
            _drop("YES price not strictly between 0 and 1 (already settled)")
        else:
            seen.add(p["id"])
            rows.append(p)
    df = pd.DataFrame(rows).reset_index(drop=True)
    df.to_csv(f"{OUT}/markets_clean.csv", index=False)
    return df


# RELATIONSHIP RULES
# Decide if two markets are logically linked. Uses parsed fields only, never text similarity,
# so these labels are our ground truth for judging retrieval.
def verify(a, b):
    """Decide how two parsed markets a and b are logically linked.

    Returns (label, direction). label is 'implies', 'excl' (mutually exclusive), 'equiv' or None.
    direction = +1 means a implies b, -1 means b implies a, 0 otherwise."""
    if a["asset"] != b["asset"] or a["date"] != b["date"]:
        return None, 0
    ka, kb = a["kind"], b["kind"]
    pair = {ka, kb}
    # "reach"/"dip" markets depend on the whole window, not just its end: require the same event
    if ka in ("reach", "dip") and a.get("group") and b.get("group") and a["group"] != b["group"]:
        return None, 0
    if ka == kb and ka in ("above_on", "reach"):      # higher strike implies lower strike
        if a["lo"] == b["lo"]:
            return "equiv", 0
        return "implies", (1 if a["lo"] > b["lo"] else -1)
    if ka == kb and ka in ("below_on", "dip"):        # lower strike implies higher strike
        if a["lo"] == b["lo"]:
            return "equiv", 0
        return "implies", (1 if a["lo"] < b["lo"] else -1)
    if ka == kb == "between":                         # non-overlapping buckets cannot both happen
        if a["hi"] <= b["lo"] or b["hi"] <= a["lo"]:
            return "excl", 0
        return None, 0
    if pair == {"above_on", "below_on"}:
        up, dn = (a, b) if ka == "above_on" else (b, a)
        if up["lo"] >= dn["lo"]:
            return "excl", 0
        return None, 0
    if pair == {"between", "above_on"}:
        bk, up = (a, b) if ka == "between" else (b, a)
        if bk["lo"] > up["lo"]:  # bucket lies strictly above the strike -> bucket implies "above"
            return "implies", (1 if bk is a else -1)
        if bk["hi"] <= up["lo"]:
            return "excl", 0
    if pair == {"between", "below_on"}:
        bk, dn = (a, b) if ka == "between" else (b, a)
        if bk["hi"] <= dn["lo"]:
            return "implies", (1 if bk is a else -1)
        if bk["lo"] >= dn["lo"]:
            return "excl", 0
    return None, 0


def admissible(label, direction):
    """Joint outcomes (yA, yB) that are still possible given the relationship. 1 = YES, 0 = NO."""
    s = {(0, 0), (0, 1), (1, 0), (1, 1)}
    if label == "implies":
        s.discard((1, 0) if direction == 1 else (0, 1))  # premise YES with conclusion NO is impossible
    elif label == "excl":
        s.discard((1, 1))
    elif label == "equiv":
        s = {(0, 0), (1, 1)}
    return s


# ARBITRAGE SEARCH
# Price every YES/NO combination for a pair and keep those with a guaranteed profit.
def price(m, pos, mode):
    """Cost of buying YES (pos=1) or NO (pos=0) in market m, at 'mid' or 'ask' prices."""
    if mode == "mid":
        return m["yes_mid"] if pos == 1 else m["no_mid"]
    v = m["yes_ask"] if pos == 1 else m["no_ask"]
    return v if v is not None and not (isinstance(v, float) and math.isnan(v)) else None


def evaluate_pair(a, b, label, direction, mode="mid", f=0.0):
    """Check the 4 YES/NO combinations for one pair. Returns the profitable portfolios.

    profit = (worst-case payout over the admissible outcomes) - (cost of both positions) - 2f
    """
    scen = admissible(label, direction)
    out = []
    for pa, pb in itertools.product((1, 0), repeat=2):  # 1 = buy YES, 0 = buy NO
        ca, cb = price(a, pa, mode), price(b, pb, mode)
        if ca is None or cb is None:
            continue
        vmin = min((ya if pa else 1 - ya) + (yb if pb else 1 - yb) for ya, yb in scen)
        gross = vmin - ca - cb
        net = gross - 2 * f
        if net > 1e-9:
            out.append({"a": a["id"], "b": b["id"], "pos_a": "YES" if pa else "NO", "pos_b": "YES" if pb else "NO",
                        "label": label, "cost": round(ca + cb, 4), "vmin": vmin, "gross": round(gross, 4),
                        "net": round(net, 4), "breakeven_f": round(gross / 2, 4)})
    return out


def exhaustive_search(markets, mode="mid", f=0.0):
    """Baseline: check every pair of markets (4 portfolios per pair).

    Input: list of market dicts, price mode ('mid' or 'ask'), cost per position f.
    Returns: (list of profitable portfolios, number of portfolios evaluated)."""
    found, evaluated = [], 0
    for i, j in itertools.combinations(range(len(markets)), 2):
        label, d = verify(markets[i], markets[j])
        evaluated += 4
        found += evaluate_pair(markets[i], markets[j], label, d, mode, f)
    return found, evaluated


def build_graph(markets, pairs=None, closure=False):
    """Directed graph of verified relationships.
    pairs=None -> verify every pair (full graph); otherwise only verify the given candidate pairs
    (e.g. the ones semantic retrieval returned). closure=True adds implied A->C edges from A->B->C."""
    G = nx.DiGraph()
    G.add_nodes_from(range(len(markets)))
    candidates = itertools.combinations(range(len(markets)), 2) if pairs is None else pairs
    for i, j in candidates:
        label, d = verify(markets[i], markets[j])
        if label == "implies":
            if d == 1:
                G.add_edge(i, j, label="implies")
            else:
                G.add_edge(j, i, label="implies")
        elif label in ("excl", "equiv"):  # symmetric relations: edges both ways
            G.add_edge(i, j, label=label)
            G.add_edge(j, i, label=label)
    if closure:  # transitive closure over implication (and equivalence) edges only
        imp = nx.DiGraph([(u, v) for u, v, l in G.edges(data="label") if l in ("implies", "equiv")])
        for u, v in nx.transitive_closure(imp, reflexive=False).edges():
            if u != v and not G.has_edge(u, v) and not G.has_edge(v, u):
                G.add_edge(u, v, label="implies_closure")
    return G


def graph_search(markets, G, mode="mid", f=0.0):
    """Graph-guided search: only check pairs joined by an edge in G.

    Input: list of market dicts, graph from build_graph, price mode, cost per position f.
    Returns: (list of profitable portfolios, number of portfolios evaluated)."""
    found, evaluated, done = [], 0, set()
    for u, v in G.edges():
        i, j = min(u, v), max(u, v)
        if (i, j) in done:
            continue
        done.add((i, j))
        label, d = verify(markets[i], markets[j])  # payoff check always uses the verified constraint
        evaluated += 4
        found += evaluate_pair(markets[i], markets[j], label, d, mode, f)
    return found, evaluated


def opp_keys(found):
    """Turn a list of opportunities into a set of (market A, market B, position A, position B) so lists can be compared."""
    return {(o["a"], o["b"], o["pos_a"], o["pos_b"]) for o in found}


def recall(found, ref):
    """Share of the reference opportunities (ref) that were also found. None if ref is empty."""
    r = opp_keys(ref)
    return None if not r else len(opp_keys(found) & r) / len(r)


# SYNTHETIC DATA AND TESTS
# Small hand-made cases where we know the right answer, plus a scaling experiment.
def mk(id_, asset, kind, lo, yes, date="2026-12-31", hi=None, ask_spread=0.01):
    """Make one synthetic market dict for tests. ask prices are the mid price plus a small spread."""
    return {"id": id_, "question": f"{asset} {kind} {lo}", "asset": asset, "kind": kind, "lo": lo,
            "hi": hi if hi is not None else lo, "date": date, "yes_mid": yes, "no_mid": round(1 - yes, 4),
            "yes_ask": min(yes + ask_spread, 1), "no_ask": min(1 - yes + ask_spread, 1)}


def correctness_tests():
    """Run small hand-made cases where we know the right answer (T1 to T7).

    Returns a list of {test, passed} and saves results/correctness_tests.csv."""
    results = []

    def check(name, cond):
        """Record one test result."""
        results.append({"test": name, "passed": bool(cond)})

    # T1: the illustrative example from Section 2.3 (B implies A, mispriced)
    A, B = mk("A", "BTC", "above_on", 100_000, 0.45), mk("B", "BTC", "above_on", 110_000, 0.50)
    f0, _ = exhaustive_search([A, B])
    check("T1 mispriced implication found with profit 0.05", len(f0) == 1 and abs(f0[0]["net"] - 0.05) < 1e-9
          and (f0[0]["pos_a"], f0[0]["pos_b"]) == ("YES", "NO"))
    f1, _ = exhaustive_search([A, B], f=0.01)
    check("T1b same portfolio with f=0.01 gives 0.03", len(f1) == 1 and abs(f1[0]["net"] - 0.03) < 1e-9)
    # T2: consistently priced ladder -> nothing
    ladder = [mk(f"L{k}", "BTC", "above_on", k, p) for k, p in [(90e3, .8), (100e3, .6), (110e3, .4), (120e3, .2)]]
    check("T2 consistent ladder has no arbitrage", not exhaustive_search(ladder)[0])
    # T3: mutually exclusive buckets whose YES prices sum to 1.10
    E1 = mk("E1", "BTC", "between", 100e3, 0.60, hi=102e3)
    E2 = mk("E2", "BTC", "between", 102e3, 0.50, hi=104e3)
    f3, _ = exhaustive_search([E1, E2])
    check("T3 exclusive buckets: NO+NO earns 0.10", len(f3) == 1 and abs(f3[0]["net"] - 0.10) < 1e-9)
    # T4: unrelated markets (different asset) with tempting prices -> nothing
    U1, U2 = mk("U1", "BTC", "above_on", 100e3, 0.2), mk("U2", "ETH", "above_on", 4e3, 0.2)
    check("T4 unrelated markets never produce arbitrage", not exhaustive_search([U1, U2])[0])
    # T5: break-even (profit exactly 0) is not arbitrage
    Z1, Z2 = mk("Z1", "BTC", "above_on", 100e3, 0.5), mk("Z2", "BTC", "above_on", 110e3, 0.5)
    check("T5 break-even portfolio rejected", not exhaustive_search([Z1, Z2])[0])
    # T6: transitive closure recovers an opportunity on a missing edge (A->B->C, only A,C mispriced)
    C1 = mk("C1", "BTC", "reach", 130e3, 0.30)
    C2 = mk("C2", "BTC", "reach", 120e3, 0.32)
    C3 = mk("C3", "BTC", "reach", 110e3, 0.28)
    mk3 = [C1, C2, C3]
    partial = [(0, 1), (1, 2)]  # retrieval only surfaced adjacent strikes
    ref, _ = exhaustive_search(mk3)
    g_no, _ = graph_search(mk3, build_graph(mk3, partial))
    g_cl, _ = graph_search(mk3, build_graph(mk3, partial, closure=True))
    check("T6 missing edge loses an opportunity; transitive closure recovers it",
          recall(g_no, ref) < 1 and recall(g_cl, ref) == 1)
    # T7: graph-guided equals exhaustive on a random synthetic set with full graph
    syn = synthetic_markets(60, seed=7)
    ex, _ = exhaustive_search(syn)
    gg, _ = graph_search(syn, build_graph(syn))
    check("T7 full-graph search finds exactly the exhaustive opportunities", opp_keys(ex) == opp_keys(gg))
    pd.DataFrame(results).to_csv(f"{OUT}/correctness_tests.csv", index=False)
    SUMMARY["correctness_tests"] = results
    return results


def synthetic_markets(n, seed=0, violation_rate=0.15):
    """Ladders of threshold markets across assets/dates: consistent prices plus injected violations."""
    rng = np.random.default_rng(seed)
    assets = {"BTC": 100_000, "ETH": 4_000, "SOL": 200}
    dates = ["2026-12-19", "2026-12-26", "2026-12-31", "2027-01-31"]
    out, idx = [], 0
    while len(out) < n:
        asset = rng.choice(list(assets))
        base = assets[asset]
        date = rng.choice(dates)
        kind = rng.choice(["above_on", "reach", "between"])
        size = int(rng.integers(3, 7))
        strikes = sorted(base * (0.8 + 0.08 * np.arange(size)))
        if kind == "between":
            probs = rng.dirichlet(np.ones(size))
            for k, p in zip(strikes, probs):
                yes = float(np.clip(p + (0.15 if rng.random() < violation_rate else 0), .01, .99))
                out.append(mk(f"S{idx}", asset, "between", float(k), round(yes, 3), date, hi=float(k + base * .08)))
                idx += 1
        else:
            probs = np.sort(rng.uniform(.05, .95, size))[::-1]  # higher strike -> lower prob (consistent)
            for k, p in zip(strikes, probs):
                yes = float(np.clip(p, .01, .99))
                out.append(mk(f"S{idx}", asset, kind, float(k), round(yes, 3), date))
                idx += 1
            if rng.random() < violation_rate * size and size >= 2:  # swap two neighbours -> mispricing
                i = len(out) - size + int(rng.integers(0, size - 1))
                out[i]["yes_mid"], out[i + 1]["yes_mid"] = out[i + 1]["yes_mid"], out[i]["yes_mid"]
                for m in (out[i], out[i + 1]):
                    m["no_mid"] = round(1 - m["yes_mid"], 4)
                    m["yes_ask"], m["no_ask"] = min(m["yes_mid"] + .01, 1), min(m["no_mid"] + .01, 1)
    return out[:n]


def scaling_experiment(sizes=(10, 25, 50, 100, 200, 400), reps=3):
    """Q1 on synthetic data: portfolios evaluated and runtime as the number of markets grows.

    Returns a table (also saved as results/q1_scaling_synthetic.csv)."""
    rows = []
    for n in sizes:
        mkts = synthetic_markets(n, seed=n)
        G, t_build = time_it(build_graph, mkts, reps=reps)
        (ex, ev_ex), t_ex = time_it(exhaustive_search, mkts, reps=reps)
        (gg, ev_gg), t_gg = time_it(graph_search, mkts, G, reps=reps)
        rows.append({"n": n, "edges(unique pairs)": ev_gg // 4, "graph_density": round((ev_gg // 4) / (n * (n - 1) / 2), 4),
                     "exhaustive_portfolios": ev_ex, "graph_portfolios": ev_gg,
                     "candidate_reduction": round(1 - ev_gg / ev_ex, 4),
                     "opps_exhaustive": len(ex), "opps_graph": len(gg), "recall": recall(gg, ex),
                     "exhaustive_ms": t_ex, "graph_search_ms": t_gg, "graph_build_ms": t_build})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/q1_scaling_synthetic.csv", index=False)
    SUMMARY["q1_scaling_synthetic"] = rows
    return df


# SEMANTIC RETRIEVAL
# Find likely-related pairs from question text: keyword overlap vs. sentence embeddings.
def jaccard_sim(texts):
    """Keyword baseline: |words in common| / |words in either| for every pair of questions.

    Input: list of question strings.  Returns: n x n similarity matrix."""
    from sklearn.feature_extraction.text import CountVectorizer
    X = CountVectorizer(token_pattern=r"[a-z0-9$,.]+", binary=True).fit_transform(texts)  # 1 if word in question
    inter = (X @ X.T).toarray()                       # words in common
    sizes = np.asarray(X.sum(axis=1)).ravel()
    union = sizes[:, None] + sizes[None, :] - inter   # words in either
    return inter / np.maximum(union, 1)


def embedding_sim(texts):
    """Cosine similarity of all-MiniLM-L6-v2 sentence embeddings for every pair of questions.

    Input: list of question strings.  Returns: n x n similarity matrix."""
    try:
        from sentence_transformers import SentenceTransformer
        t0 = time.perf_counter()
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        SUMMARY["similarity_ms"]["embeddings: one-time model load"] = round(1000 * (time.perf_counter() - t0), 2)
        E, t_enc = time_it(model.encode, texts, normalize_embeddings=True, show_progress_bar=False)
        SUMMARY["similarity_ms"]["embeddings: encode all questions"] = t_enc
        SUMMARY["embedding_backend"] = "sentence-transformers/all-MiniLM-L6-v2"
    except Exception as e:  # offline fallback so the pipeline still runs; NOT what the report should use
        from sklearn.feature_extraction.text import TfidfVectorizer
        E = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts).toarray()
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        SUMMARY["embedding_backend"] = f"TFIDF_FALLBACK ({type(e).__name__})"
    # Vectors are unit length, so the dot product is the cosine similarity. (macOS's BLAS can raise
    # spurious floating-point warnings here, so we silence them and check the result ourselves.)
    with np.errstate(all="ignore"):
        S, t_cos = time_it(lambda: E @ E.T)
    SUMMARY["similarity_ms"]["embeddings: all-pairs cosine"] = t_cos
    assert np.isfinite(S).all(), "embedding similarities contain NaN/inf"
    return S


def topk_pairs(S, k, allowed=None):
    """Each market keeps its k most similar markets. Returns unique (i, j) pairs with i < j.
    allowed[i, j] = False blocks a pair (used for the same-asset filter)."""
    n = S.shape[0]
    pairs = set()
    for i in range(n):
        row = S[i].astype(float).copy()
        row[i] = -np.inf  # never retrieve yourself
        if allowed is not None:
            row[~allowed[i]] = -np.inf
        valid = np.where(np.isfinite(row))[0]
        for j in valid[np.argsort(-row[valid])][:k]:
            pairs.add((min(i, j), max(i, j)))
    return pairs


def retrieval_experiment(df):
    """Q3: score each retrieval method against the rule-based labels for every k.

    Input: clean DataFrame.  Returns: (results table, {(method, k): set of retrieved pairs}).
    Saves results/q3_retrieval.csv."""
    mk_list = df.to_dict("records")
    n = len(mk_list)
    texts = df["question"].tolist()
    # Ground truth: every pair verify() labels. It reads parsed fields only, never the similarity scores.
    truth = {(i, j) for i, j in itertools.combinations(range(n), 2) if verify(mk_list[i], mk_list[j])[0]}
    total = n * (n - 1) // 2
    same_asset = np.array([[a["asset"] == b["asset"] for b in mk_list] for a in mk_list])

    SUMMARY["similarity_ms"] = {}
    S_jac, t_jac = time_it(jaccard_sim, texts)  # median of 3, so the one-time import is not counted
    SUMMARY["similarity_ms"]["keyword (Jaccard): all pairs"] = t_jac
    S_emb = embedding_sim(texts)
    topk_ms = time_it(topk_pairs, S_emb, 5)[1]
    SUMMARY["similarity_ms"]["top-k selection (k=5)"] = topk_ms
    methods = {  # name -> (similarity matrix, allowed-pairs mask)
        "keyword (Jaccard)": (S_jac, None),
        "embeddings": (S_emb, None),
        "embeddings + same-asset filter": (S_emb, same_asset),
    }
    rows, cand_sets = [], {}
    for name, (S, allowed) in methods.items():
        for k in K_VALUES:
            P = topk_pairs(S, k, allowed)
            tp = len(P & truth)
            prec = tp / len(P) if P else 0
            rec = tp / len(truth) if truth else 0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            rows.append({"method": name, "k": k, "pairs_retained": len(P), "true_pairs_found": tp,
                         "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                         "candidate_reduction": round(1 - len(P) / total, 4)})
            cand_sets[(name, k)] = P
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/q3_retrieval.csv", index=False)
    # Error examples at k=5 for the report: most confident false positives, least similar false negatives
    P5 = cand_sets[("embeddings", 5)]
    fps = sorted(P5 - truth, key=lambda p: -S_emb[p])[:8]
    fns = sorted(truth - P5, key=lambda p: S_emb[p])[:8]
    examples = {"false_positives": [{"a": texts[i], "b": texts[j], "cos": round(float(S_emb[i, j]), 3)} for i, j in fps],
                "false_negatives": [{"a": texts[i], "b": texts[j], "cos": round(float(S_emb[i, j]), 3),
                                     "label": verify(mk_list[i], mk_list[j])[0]} for i, j in fns]}
    labels = Counter(verify(mk_list[i], mk_list[j])[0] for i, j in truth)
    SUMMARY["q3_retrieval"] = {"n_markets": n, "total_pairs": total, "true_related_pairs": len(truth),
                               "label_counts": dict(labels), "rows": rows, "error_examples_k5": examples}
    return out, cand_sets


# REAL-DATA EXPERIMENTS
# Q1 (search), Q2 (transaction costs) and the full retrieval -> search pipeline.
def real_experiments(df, cand_sets):
    """Q1, Q2 and integration on the real markets.

    Input: clean DataFrame and the candidate pairs from retrieval_experiment.
    Returns: (full verified graph, {'mid'/'ask': opportunities found by exhaustive search}, integration rows).
    Saves opportunities_mid/ask.csv, q2_transaction_costs.csv and integration.csv."""
    mkts = df.to_dict("records")
    G, t_build = time_it(build_graph, mkts)  # full verified graph: checks every pair once
    res, opps = {}, {}
    for mode in ("mid", "ask"):
        (ex, ev_ex), t_ex = time_it(exhaustive_search, mkts, mode)
        (gg, ev_gg), t_gg = time_it(graph_search, mkts, G, mode)
        opps[mode] = ex
        res[mode] = {"exhaustive_portfolios": ev_ex, "graph_portfolios": ev_gg,
                     "candidate_reduction": round(1 - ev_gg / ev_ex, 4) if ev_ex else None,
                     "opps_exhaustive": len(ex), "opps_graph": len(gg), "recall": recall(gg, ex),
                     "exhaustive_ms": t_ex, "graph_search_ms": t_gg, "graph_build_ms": t_build,
                     "graph_unique_pairs": ev_gg // 4,
                     "breakeven_quantiles": (pd.Series([o["breakeven_f"] for o in ex]).quantile([.1, .25, .5, .75, .9])
                                             .round(4).to_dict() if ex else {})}
        pd.DataFrame(ex).to_csv(f"{OUT}/opportunities_{mode}.csv", index=False)

    # Q2: rerun the search at each fixed cost per position
    tx_rows = []
    for mode in ("mid", "ask"):
        for f in TX_COSTS:
            o, _ = graph_search(mkts, G, mode, f)
            tx_rows.append({"price_mode": mode, "cost_per_position": f, "profitable_portfolios": len(o),
                            "mean_net_profit": round(float(np.mean([x["net"] for x in o])), 4) if o else 0.0})
    pd.DataFrame(tx_rows).to_csv(f"{OUT}/q2_transaction_costs.csv", index=False)

    # Integration: retrieval -> verify retrieved pairs only -> graph -> search (mid prices, f=0)
    ex_ref, ev_ex = opps["mid"], res["mid"]["exhaustive_portfolios"]
    integ = [{"pipeline": "exhaustive search", "portfolios": ev_ex, "opps": len(ex_ref),
              "recall": 1.0 if ex_ref else None, "build_ms": 0.0, "search_ms": res["mid"]["exhaustive_ms"]},
             {"pipeline": "graph-guided (all verified relationships)", "portfolios": res["mid"]["graph_portfolios"],
              "opps": res["mid"]["opps_graph"], "recall": res["mid"]["recall"],
              "build_ms": t_build, "search_ms": res["mid"]["graph_search_ms"]}]
    for name in ("keyword (Jaccard)", "embeddings", "embeddings + same-asset filter"):
        for k in (5, 10):
            for cl in (False, True):
                Gr, t_b = time_it(build_graph, mkts, cand_sets[(name, k)], closure=cl)
                (g, ev), t_s = time_it(graph_search, mkts, Gr)
                integ.append({"pipeline": f"{name}, k={k}" + (" + transitive closure" if cl else ""),
                              "portfolios": ev, "opps": len(g), "recall": recall(g, ex_ref),
                              "build_ms": t_b, "search_ms": t_s})
    for r in integ:
        r["candidate_reduction"] = round(1 - r["portfolios"] / ev_ex, 4) if ev_ex else None
    pd.DataFrame(integ).to_csv(f"{OUT}/integration.csv", index=False)
    SUMMARY["q1_real"] = res
    SUMMARY["q2_transaction_costs"] = tx_rows
    SUMMARY["integration"] = integ
    return G, opps, integ


# FIGURES
# Every chart used in the report is drawn here and saved to results/.
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
GREY, TEXT, MUTED = "#b5b5b5", "#191919", "#666666"
KIND_NAMES = {"above_on": "Closes above", "below_on": "Closes below", "between": "Closes in range",
              "reach": "Touches (reach)", "dip": "Touches below (dip)"}


def _setup_matplotlib():
    """Load matplotlib without a screen and set one clean style shared by every figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                         "lines.linewidth": 2, "lines.markersize": 7, "savefig.dpi": 200})
    return plt


def _money(v):
    """Dollar label. The backslash stops matplotlib reading "$...$" as a math formula."""
    return f"\\${v:,.0f}" if v >= 10 else f"\\${v:,.2f}"


def fig_pipeline(plt):
    """Diagram of the pipeline with the real-data counts on each step."""
    d, q = SUMMARY.get("dataset", {}), SUMMARY.get("q3_retrieval", {})
    raw = SUMMARY.get("data_collection", {}).get("raw_markets")
    steps = [("Polymarket\nAPI", f"{raw:,} raw\nmarkets" if raw else "raw markets"),
             ("Parse\nquestions", f"{d.get('markets_after_parsing', 0):,}\nthreshold markets"),
             ("Find candidate\npairs", "keyword or\nembeddings, top-k"),
             ("Verify with\nlogic rules", f"{q.get('true_related_pairs', 0):,}\nrelated pairs"),
             ("Build\ngraph", "markets = nodes\nlinks = edges"),
             ("Search\nportfolios", "4 YES/NO\ncombos per edge"),
             ("Apply\ncosts", "mid vs. ask prices\n\\$0 to \\$0.05 each")]
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.set_axis_off()
    w, gap = 1.45, 0.3
    for i, (title, sub) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 0), w, 1, facecolor="#eaf2fc", edgecolor=BLUE, linewidth=1.5))
        ax.text(x + w / 2, 0.7, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, 0.28, sub, ha="center", va="center", fontsize=8, color=MUTED)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap, 0.5), xytext=(x + w, 0.5),
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
    ax.set_xlim(-0.05, len(steps) * (w + gap) - gap + 0.05)
    ax.set_ylim(-0.1, 1.1)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_pipeline.png")
    plt.close(fig)


def fig_data_overview(plt, df):
    """What the dataset looks like: markets by asset and by kind."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    by_asset = df["asset"].value_counts()
    by_kind = df["kind"].map(KIND_NAMES).value_counts()
    for ax, counts, title in ((axes[0], by_asset, "Markets by asset"), (axes[1], by_kind, "Markets by question type")):
        counts = counts.sort_values()
        ax.barh(counts.index, counts.values, color=BLUE, height=0.6)
        for y, v in enumerate(counts.values):
            ax.text(v + counts.max() * 0.01, y, f"{v}", va="center", fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Number of markets")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, counts.max() * 1.12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_data_overview.png")
    plt.close(fig)


def _example_cluster(mkts, opps_mid):
    """Markets that share an asset and settlement time with the largest mid-price opportunity."""
    if not opps_mid:
        return None, []
    best = max(opps_mid, key=lambda o: o["gross"])
    a = next(m for m in mkts if m["id"] == best["a"])
    if a["kind"] in ("reach", "dip"):
        members = [m for m in mkts if m["asset"] == a["asset"] and m["date"] == a["date"] and m["group"] == a["group"]]
    else:
        members = [m for m in mkts if m["asset"] == a["asset"] and m["date"] == a["date"]
                   and m["kind"] in ("above_on", "below_on", "between")]
    return a, members


def fig_example_ladder(plt, mkts, opps_mid):
    """Real prices for one strike ladder, so readers can see what a mispricing looks like."""
    a, members = _example_cluster(mkts, opps_mid)
    if not members:
        return
    date = a["date"][:10]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for kind, color, marker in (("above_on", BLUE, "o"), ("below_on", ORANGE, "s")):
        pts = sorted((m["lo"], m["yes_mid"]) for m in members if m["kind"] == kind)
        if pts:
            ax.plot(*zip(*pts), marker=marker, color=color, label=f"\"{KIND_NAMES[kind].lower()} X\"")
    ax.set_xlabel("Strike price X")
    ax.set_ylabel("YES price (= implied probability)")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(f"{a['asset']} markets settling {date}", loc="left", fontsize=11)
    ax.legend(loc="center right")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _money(v)))
    ax = axes[1]
    buckets = sorted((m["lo"], m["hi"], m["yes_mid"]) for m in members if m["kind"] == "between")
    if buckets:
        labels = [f"{_money(lo)}-\n{_money(hi)}" for lo, hi, _ in buckets]
        ax.bar(range(len(buckets)), [p for *_, p in buckets], color=BLUE, width=0.7)
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("YES price")
        ax.grid(axis="x", visible=False)
        total = sum(p for *_, p in buckets)
        ax.set_title(f"Price-range markets (YES prices sum to {total:.3f})", loc="left", fontsize=11)
    else:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_example_ladder.png")
    plt.close(fig)


def fig_graph_example(plt, mkts, opps_mid):
    """The verified relationship graph for one ladder, with the profitable pairs highlighted."""
    a, members = _example_cluster(mkts, opps_mid)
    if len(members) < 2:
        return
    rows = {"above_on": 2, "between": 1, "below_on": 0, "reach": 1, "dip": 0}
    pos = {m["id"]: (m["lo"] if m["kind"] != "between" else (m["lo"] + m["hi"]) / 2, rows[m["kind"]]) for m in members}
    ids = {m["id"] for m in members}
    opp_pairs = {frozenset((o["a"], o["b"])) for o in opps_mid if o["a"] in ids and o["b"] in ids}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    n_edges = 0
    for m1, m2 in itertools.combinations(members, 2):
        if verify(m1, m2)[0] is None:
            continue
        n_edges += 1
        (x1, y1), (x2, y2) = pos[m1["id"]], pos[m2["id"]]
        hot = frozenset((m1["id"], m2["id"])) in opp_pairs
        ax.plot([x1, x2], [y1, y2], color=RED if hot else GREY, lw=2.2 if hot else 0.6,
                alpha=1 if hot else 0.35, zorder=3 if hot else 1)
    for m in members:
        x, y = pos[m["id"]]
        ax.scatter([x], [y], s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Closes below X", "Closes in range" if a["kind"] not in ("reach", "dip") else "Touches X",
                        "Closes above X"])
    ax.set_ylim(-0.4, 2.4)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _money(v)))
    ax.set_xlabel("Strike price (middle of the range for range markets)")
    ax.grid(False)
    ax.plot([], [], color=GREY, lw=1, label=f"verified relationship ({n_edges} edges)")
    ax.plot([], [], color=RED, lw=2.2, label=f"pricing inconsistency at mid prices ({len(opp_pairs)} pairs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.set_title(f"Relationship graph: {len(members)} {a['asset']} markets settling {a['date'][:10]}",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_graph_example.png")
    plt.close(fig)


def fig_scaling(plt, scal):
    """Q1 figure: portfolios evaluated by exhaustive vs. graph-guided search as the synthetic data grows."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(scal["n"], scal["exhaustive_portfolios"], "o-", color=BLUE)
    ax.plot(scal["n"], scal["graph_portfolios"], "s-", color=ORANGE)
    last = scal.iloc[-1]
    ax.text(last["n"], last["exhaustive_portfolios"] * 1.4, "Exhaustive", ha="right", color=TEXT)
    ax.text(last["n"], last["graph_portfolios"] * 1.4, "Graph-guided", ha="right", color=TEXT)
    ax.set_yscale("log")
    ax.set_xlabel("Number of markets")
    ax.set_ylabel("Portfolios evaluated (log scale)")
    ax.set_title("Candidate portfolios vs. dataset size (synthetic)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_q1_scaling.png")
    plt.close(fig)


def fig_tx(plt, tx):
    """Q2 figure: number of profitable portfolios at each transaction cost, for mid and ask prices."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (mode, g), color, marker in zip(tx.groupby("price_mode", sort=False), (BLUE, ORANGE), ("o", "s")):
        ax.plot(g["cost_per_position"], g["profitable_portfolios"], marker=marker, color=color,
                label=f"{mode} prices")
        ax.annotate(f"{g['profitable_portfolios'].iloc[0]}", (0, g["profitable_portfolios"].iloc[0]),
                    textcoords="offset points", xytext=(8, 2), fontsize=9)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Transaction cost per position ($)")
    ax.set_ylabel("Profitable portfolios (symlog scale)")
    ax.set_title("Effect of transaction costs", loc="left", fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_q2_tx.png")
    plt.close(fig)


def fig_breakeven(plt, opps):
    """Distribution of break-even cost per position, with the tested cost levels marked."""
    mid = [o["breakeven_f"] for o in opps.get("mid", [])]
    if not mid:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bins = np.linspace(0, max(max(mid), 0.0055) * 1.05, 25)
    ax.hist(mid, bins=bins, color=BLUE, edgecolor="white", linewidth=1, label=f"mid prices ({len(mid)})")
    ask = [o["breakeven_f"] for o in opps.get("ask", [])]
    if ask:
        ax.hist(ask, bins=bins, color=ORANGE, edgecolor="white", linewidth=1, label=f"ask prices ({len(ask)})")
    ax.axvline(0.005, color=MUTED, linestyle="--", lw=1.2)
    ax.text(0.005, ax.get_ylim()[1] * 0.92, " $0.005 cost level", color=MUTED, fontsize=9)
    ax.set_xlabel("Break-even cost per position ($)")
    ax.set_ylabel("Number of portfolios")
    ax.set_title("How much cost each opportunity can absorb", loc="left", fontsize=11)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_q2_breakeven.png")
    plt.close(fig)


def fig_retrieval(plt, retr):
    """Q3 figure: precision and recall of each retrieval method for every k."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    styles = {"keyword (Jaccard)": (BLUE, "-", "o"), "embeddings": (ORANGE, "-", "s"),
              "embeddings + same-asset filter": (AQUA, "--", "^")}
    for name, (color, ls, marker) in styles.items():
        g = retr[retr["method"] == name]
        axes[0].plot(g["k"], g["precision"], linestyle=ls, marker=marker, color=color, label=name)
        axes[1].plot(g["k"], g["recall"], linestyle=ls, marker=marker, color=color, label=name)
    for ax, t in zip(axes, ("Precision", "Recall")):
        ax.set_xlabel("k (neighbours retrieved per market)")
        ax.set_ylabel(t)
        ax.set_xticks(K_VALUES)
        ax.set_title(f"Retrieval {t.lower()} vs. k", loc="left", fontsize=11)
    axes[1].legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_q3_retrieval.png")
    plt.close(fig)


# where each point's label goes in the integration chart: (x offset, y offset, alignment)
LABEL_OFFSETS = {"Jaccard, k=5": (-8, -4, "right"), "Jaccard, k=5 + closure": (8, -10, "left"),
                 "Jaccard, k=10": (8, -8, "left"), "Jaccard, k=10 + closure": (8, 2, "left"),
                 "Embeddings, k=5": (-8, -4, "right"), "Embeddings, k=5 + closure": (-8, 2, "right"),
                 "Embeddings, k=10": (-8, -4, "right"), "Embeddings, k=10 + closure": (8, -3, "left")}


def fig_integration(plt, integ):
    """Trade-off: portfolios checked (cost) vs. share of opportunities kept (benefit)."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for r in integ:
        name = r["pipeline"]
        if "same-asset" in name:  # identical to plain embeddings at k=5 and k=10; left out to avoid overlap
            continue
        if name.startswith("keyword"):
            color = BLUE
        elif name.startswith("embeddings"):
            color = ORANGE
        else:
            color = MUTED
        marker = "^" if "closure" in name else "o"
        ax.scatter(r["portfolios"], 100 * (r["recall"] or 0), color=color, marker=marker, s=70,
                   edgecolor="white", linewidth=1.5, zorder=3)
        short = (name.replace("keyword (Jaccard)", "Jaccard").replace("embeddings", "Embeddings")
                 .replace(" + transitive closure", " + closure").replace("graph-guided (all verified relationships)",
                                                                         "Full verified graph")
                 .replace("exhaustive search", "Exhaustive"))
        dx, dy, ha = LABEL_OFFSETS.get(short, (7, -3, "left"))
        ax.annotate(short, (r["portfolios"], 100 * (r["recall"] or 0)), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(min(r["portfolios"] for r in integ) / 4, max(r["portfolios"] for r in integ) * 8)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Portfolios evaluated (log scale, fewer = cheaper)")
    ax.set_ylabel("Opportunities recovered (%)")
    ax.set_title("Integration: search cost vs. opportunities kept", loc="left", fontsize=11)
    ax.scatter([], [], color=BLUE, label="Jaccard retrieval")
    ax.scatter([], [], color=ORANGE, label="Embedding retrieval")
    ax.scatter([], [], color=MUTED, marker="^", label="triangle = with transitive closure")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_integration.png")
    plt.close(fig)


def make_figures(scal, df=None, retr=None, opps=None, integ=None):
    """Draw every figure. Only the synthetic scaling figure is drawn if there is no real data."""
    plt = _setup_matplotlib()
    fig_scaling(plt, scal)
    if df is None or retr is None:
        return
    mkts = df.to_dict("records")
    fig_pipeline(plt)
    fig_data_overview(plt, df)
    fig_example_ladder(plt, mkts, opps["mid"])
    fig_graph_example(plt, mkts, opps["mid"])
    fig_tx(plt, pd.DataFrame(SUMMARY["q2_transaction_costs"]))
    fig_breakeven(plt, opps)
    fig_retrieval(plt, retr)
    fig_integration(plt, integ)


# MAIN
# Runs everything in order and prints a summary.
def main():
    """Read the command-line options, run all experiments in order, draw figures and save summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="pull a fresh Polymarket snapshot")
    ap.add_argument("--data", help="path to a saved snapshot (Gamma JSON list or CSV)")
    args = ap.parse_args()

    print("Running correctness tests...")
    for t in correctness_tests():
        print(("  PASS " if t["passed"] else "  FAIL ") + t["test"])
    print("Running synthetic scaling experiment...")
    scal = scaling_experiment()
    print(scal.to_string(index=False))

    df = retr = opps = integ = None
    if args.fetch or args.data:
        raw = fetch_polymarket() if args.fetch else load_raw(args.data)
        df = build_dataset(raw)
        SUMMARY["dataset"] = {"markets_after_parsing": len(df),
                              "by_asset": df["asset"].value_counts().to_dict() if len(df) else {},
                              "by_kind": df["kind"].value_counts().to_dict() if len(df) else {},
                              "markets_with_ask_prices": int(df["yes_ask"].notna().sum()) if len(df) else 0,
                              "dropped_by_reason": dict(DROPPED.most_common())}
        print(f"\nParsed {len(df)} crypto threshold markets:", json.dumps(SUMMARY["dataset"], indent=1))
        if len(df) >= 5:
            retr, cand_sets = retrieval_experiment(df)
            print("\nRetrieval:\n", retr.to_string(index=False))
            G, opps, integ = real_experiments(df, cand_sets)
            print("\nQ1 real:", json.dumps(SUMMARY["q1_real"], indent=1))
            print("\nQ2:\n", pd.DataFrame(SUMMARY["q2_transaction_costs"]).to_string(index=False))
            print("\nIntegration:\n", pd.DataFrame(integ).to_string(index=False))
        else:
            df = None
    make_figures(scal, df, retr, opps, integ)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(SUMMARY, f, indent=2, default=str)
    print(f"\nDone. Everything saved in ./{OUT}/")


if __name__ == "__main__":
    main()
