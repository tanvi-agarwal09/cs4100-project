"""
CS 4100 Final Project: Semantic Market Linking and Graph-Based Arbitrage Detection
Arielle Bello, Tanvi Agarwal

Usage (Google Colab):
    !pip install -q sentence-transformers networkx
    !python arb_project.py --fetch          # pull a fresh Polymarket snapshot and run everything
    !python arb_project.py --data my.json   # or reuse a saved snapshot (Gamma JSON or CSV)
    !python arb_project.py                  # synthetic experiments only (no real data)

Everything is written to ./results/ (summary.json, CSV tables, PNG plots).
"""
import argparse, itertools, json, math, os, re, statistics, time
from datetime import datetime, timezone

import networkx as nx
import numpy as np
import pandas as pd

OUT = "results"
os.makedirs(OUT, exist_ok=True)
TX_COSTS = [0.0, 0.005, 0.01, 0.02, 0.05]
K_VALUES = [1, 3, 5, 10, 20]
SUMMARY = {}

# ---------------------------------------------------------------------------
# 1. Data collection (Polymarket Gamma API)
# ---------------------------------------------------------------------------
GAMMA = "https://gamma-api.polymarket.com"


def fetch_polymarket(max_pages=20):
    """Pull open crypto markets. Tries the crypto events tag first, then falls back to scanning all markets."""
    import requests
    markets, endpoint = [], None
    for page in range(max_pages):
        r = requests.get(f"{GAMMA}/events", params={"tag_slug": "crypto", "active": "true", "closed": "false",
                                                    "limit": 100, "offset": 100 * page}, timeout=30)
        r.raise_for_status()
        events = r.json()
        if not events:
            break
        for ev in events:
            for m in ev.get("markets", []):
                m["_event_title"] = ev.get("title", "")
                markets.append(m)
    endpoint = f"{GAMMA}/events?tag_slug=crypto&active=true&closed=false"
    if len(markets) < 20:  # fallback
        markets = []
        for page in range(max_pages):
            r = requests.get(f"{GAMMA}/markets", params={"active": "true", "closed": "false",
                                                         "limit": 500, "offset": 500 * page}, timeout=30)
            r.raise_for_status()
            batch = r.json()
            if not batch:
                break
            markets.extend(batch)
        endpoint = f"{GAMMA}/markets?active=true&closed=false"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%MZ")
    path = f"{OUT}/raw_snapshot_{stamp}.json"
    with open(path, "w") as f:
        json.dump(markets, f)
    SUMMARY["data_collection"] = {"endpoint": endpoint, "collected_at_utc": stamp,
                                  "raw_markets": len(markets), "snapshot_file": path}
    return markets


def _float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_raw(path):
    if path.endswith(".csv"):
        return pd.read_csv(path).to_dict("records")
    with open(path) as f:
        data = json.load(f)
    SUMMARY.setdefault("data_collection", {"snapshot_file": path, "raw_markets": len(data)})
    return data


# ---------------------------------------------------------------------------
# 2. Parsing market questions into structured fields
# ---------------------------------------------------------------------------
ASSETS = {"bitcoin": "BTC", "btc": "BTC", "ethereum": "ETH", "eth": "ETH", "solana": "SOL",
          "sol": "SOL", "xrp": "XRP", "dogecoin": "DOGE", "doge": "DOGE"}


def parse_prices_in_text(text):
    vals = []
    for num, suf in re.findall(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?([kKmM])?\b", text):
        v = float(num.replace(",", ""))
        v *= {"k": 1e3, "m": 1e6}.get(suf.lower(), 1) if suf else 1
        vals.append(v)
    if not vals:  # numbers with thousands separators and no "$", e.g. "Bitcoin above 100,000 on ..."
        vals = [float(n.replace(",", "")) for n in re.findall(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", text)]
    # "$100k-102k": second number inherits the k suffix
    rng = re.search(r"\$?\s?(\d[\d,.]*)\s?([kK])?\s?(?:-|to|and)\s?\$?\s?(\d[\d,.]*)\s?([kK])\b", text)
    if rng and len(vals) < 2:
        a, b = float(rng.group(1).replace(",", "")), float(rng.group(3).replace(",", ""))
        vals = [a * 1e3, b * 1e3]
    return vals


def parse_market(m):
    """Return a structured dict, or None if the market is not a supported crypto threshold market."""
    q = str(m.get("question", ""))
    extra = str(m.get("groupItemTitle", "") or "")
    text = f"{q} {extra}"
    low = text.lower()
    if "up or down" in low:
        return None  # 15-minute / hourly direction markets: excluded by design
    asset = next((ASSETS[w] for w in re.findall(r"[a-z]+", low) if w in ASSETS), None)
    if asset is None:
        return None
    prices = parse_prices_in_text(text)
    if not prices:
        return None
    if "between" in low or (len(prices) >= 2 and re.search(r"\d\s?[kK]?\s?-\s?\$?\d", text)):
        if len(prices) < 2:
            return None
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
        return None

    # prices: displayed outcome prices (mid) and executable asks where available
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
    best_ask, best_bid = _float(m.get("bestAsk", m.get("best_ask"))), _float(m.get("bestBid", m.get("best_bid")))
    end = str(m.get("endDate", m.get("end_date", "")) or "")[:16]  # date + time: same settlement moment required
    if yes_mid is None or not end:
        return None
    return {"id": str(m.get("id", m.get("slug", q)))[:80], "question": q.strip(), "asset": asset, "kind": kind,
            "lo": lo, "hi": hi, "date": end, "yes_mid": yes_mid, "no_mid": no_mid,
            "yes_ask": best_ask, "no_ask": (1 - best_bid) if best_bid is not None else None,
            "group": str(m.get("_event_title", "") or ""),
            "volume": _float(m.get("volume")), "liquidity": _float(m.get("liquidity"))}


def build_dataset(raw):
    rows, seen = [], set()
    for m in raw:
        p = parse_market(m)
        if p and p["id"] not in seen and 0 < p["yes_mid"] < 1:
            seen.add(p["id"])
            rows.append(p)
    df = pd.DataFrame(rows).reset_index(drop=True)
    df.to_csv(f"{OUT}/markets_clean.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 3. Relationship verification (rule-based, uses parsed fields only; independent of retrieval)
# ---------------------------------------------------------------------------
def verify(a, b):
    """Return (label, direction) where label in {implies, excl, equiv, None}.
    direction=+1 means a implies b, -1 means b implies a."""
    if a["asset"] != b["asset"] or a["date"] != b["date"]:
        return None, 0
    ka, kb = a["kind"], b["kind"]
    pair = {ka, kb}
    # "reach"/"dip" markets depend on the whole window, not just its end: require the same event
    if ka in ("reach", "dip") and a.get("group") and b.get("group") and a["group"] != b["group"]:
        return None, 0
    if ka == kb and ka in ("above_on", "reach"):
        if a["lo"] == b["lo"]:
            return "equiv", 0
        return "implies", (1 if a["lo"] > b["lo"] else -1)
    if ka == kb and ka in ("below_on", "dip"):
        if a["lo"] == b["lo"]:
            return "equiv", 0
        return "implies", (1 if a["lo"] < b["lo"] else -1)
    if ka == kb == "between":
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
    """Joint outcomes (yA, yB) allowed by the relationship."""
    s = {(0, 0), (0, 1), (1, 0), (1, 1)}
    if label == "implies":
        s.discard((1, 0) if direction == 1 else (0, 1))
    elif label == "excl":
        s.discard((1, 1))
    elif label == "equiv":
        s = {(0, 0), (1, 1)}
    return s


# ---------------------------------------------------------------------------
# 4. Arbitrage evaluation and search
# ---------------------------------------------------------------------------
def price(m, pos, mode):
    if mode == "mid":
        return m["yes_mid"] if pos == 1 else m["no_mid"]
    v = m["yes_ask"] if pos == 1 else m["no_ask"]
    return v if v is not None and not (isinstance(v, float) and math.isnan(v)) else None


def evaluate_pair(a, b, label, direction, mode="mid", f=0.0):
    """Evaluate the 4 YES/NO combos. Returns list of profitable portfolios."""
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
    found, evaluated = [], 0
    for i, j in itertools.combinations(range(len(markets)), 2):
        a, b = markets[i], markets[j]
        label, d = verify(a, b)
        evaluated += 4
        found += evaluate_pair(a, b, label, d, mode, f)
    return found, evaluated


def build_graph(markets, pairs=None, closure=False):
    """Graph of verified relationships. pairs=None -> verify every pair (full graph);
    otherwise only verify the candidate pairs (e.g. from semantic retrieval)."""
    G = nx.DiGraph()
    G.add_nodes_from(range(len(markets)))
    cand = itertools.combinations(range(len(markets)), 2) if pairs is None else pairs
    for i, j in cand:
        label, d = verify(markets[i], markets[j])
        if label == "implies":
            G.add_edge(i, j, label="implies") if d == 1 else G.add_edge(j, i, label="implies")
        elif label in ("excl", "equiv"):
            G.add_edge(i, j, label=label)
            G.add_edge(j, i, label=label)
    if closure:  # transitive closure over implication edges only
        imp = nx.DiGraph([(u, v) for u, v, l in G.edges(data="label") if l in ("implies", "equiv")])
        for u, v in nx.transitive_closure(imp, reflexive=False).edges():
            if u != v and not G.has_edge(u, v) and not G.has_edge(v, u):
                G.add_edge(u, v, label="implies_closure")
    return G


def graph_search(markets, G, mode="mid", f=0.0):
    found, evaluated, done = [], 0, set()
    for u, v in G.edges():
        key = (min(u, v), max(u, v))
        if key in done:
            continue
        done.add(key)
        i, j = key
        label, d = verify(markets[i], markets[j])  # payoff check always uses the verified constraint
        evaluated += 4
        found += evaluate_pair(markets[i], markets[j], label, d, mode, f)
    return found, evaluated


def opp_keys(found):
    return {(o["a"], o["b"], o["pos_a"], o["pos_b"]) for o in found}


def recall(found, ref):
    r = opp_keys(ref)
    return None if not r else len(opp_keys(found) & r) / len(r)


# ---------------------------------------------------------------------------
# 5. Synthetic data
# ---------------------------------------------------------------------------
def mk(id_, asset, kind, lo, yes, date="2026-12-31", hi=None, ask_spread=0.01):
    return {"id": id_, "question": f"{asset} {kind} {lo}", "asset": asset, "kind": kind, "lo": lo,
            "hi": hi if hi is not None else lo, "date": date, "yes_mid": yes, "no_mid": round(1 - yes, 4),
            "yes_ask": min(yes + ask_spread, 1), "no_ask": min(1 - yes + ask_spread, 1)}


def correctness_tests():
    results = []

    def check(name, cond):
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
    C1 = mk("C1", "BTC", "reach", 130e3, 0.30); C2 = mk("C2", "BTC", "reach", 120e3, 0.32)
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
    """Ladders of threshold markets across assets/dates, consistent prices with injected violations."""
    rng = np.random.default_rng(seed)
    assets = {"BTC": 100_000, "ETH": 4_000, "SOL": 200}
    dates = ["2026-12-19", "2026-12-26", "2026-12-31", "2027-01-31"]
    out, idx = [], 0
    while len(out) < n:
        asset = rng.choice(list(assets)); base = assets[asset]; date = rng.choice(dates)
        kind = rng.choice(["above_on", "reach", "between"])
        size = int(rng.integers(3, 7))
        strikes = sorted(base * (0.8 + 0.08 * np.arange(size)))
        if kind == "between":
            probs = rng.dirichlet(np.ones(size))
            for k, p in zip(strikes, probs):
                yes = float(np.clip(p + (0.15 if rng.random() < violation_rate else 0), .01, .99))
                out.append(mk(f"S{idx}", asset, "between", float(k), round(yes, 3), date, hi=float(k + base * .08))); idx += 1
        else:
            probs = np.sort(rng.uniform(.05, .95, size))[::-1]  # higher strike -> lower prob (consistent)
            for k, p in zip(strikes, probs):
                yes = float(np.clip(p, .01, .99))
                out.append(mk(f"S{idx}", asset, kind, float(k), round(yes, 3), date)); idx += 1
            if rng.random() < violation_rate * size and size >= 2:  # swap two neighbours -> mispricing
                i = len(out) - size + int(rng.integers(0, size - 1))
                out[i]["yes_mid"], out[i + 1]["yes_mid"] = out[i + 1]["yes_mid"], out[i]["yes_mid"]
                for m in (out[i], out[i + 1]):
                    m["no_mid"] = round(1 - m["yes_mid"], 4)
                    m["yes_ask"], m["no_ask"] = min(m["yes_mid"] + .01, 1), min(m["no_mid"] + .01, 1)
    return out[:n]


def scaling_experiment(sizes=(10, 25, 50, 100, 200, 400), reps=3):
    rows = []
    for n in sizes:
        mkts = synthetic_markets(n, seed=n)
        t_ex, t_gg = [], []
        for _ in range(reps):
            t0 = time.perf_counter(); ex, ev_ex = exhaustive_search(mkts); t_ex.append(time.perf_counter() - t0)
            G = build_graph(mkts)  # graph construction timed separately below
            t0 = time.perf_counter(); gg, ev_gg = graph_search(mkts, G); t_gg.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); build_graph(mkts); t_build = time.perf_counter() - t0
        rows.append({"n": n, "edges(unique pairs)": ev_gg // 4, "graph_density": round((ev_gg // 4) / (n * (n - 1) / 2), 4),
                     "exhaustive_portfolios": ev_ex, "graph_portfolios": ev_gg,
                     "candidate_reduction": round(1 - ev_gg / ev_ex, 4),
                     "opps_exhaustive": len(ex), "opps_graph": len(gg), "recall": recall(gg, ex),
                     "exhaustive_ms": round(1000 * statistics.median(t_ex), 2),
                     "graph_search_ms": round(1000 * statistics.median(t_gg), 2),
                     "graph_build_ms": round(1000 * t_build, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/q1_scaling_synthetic.csv", index=False)
    SUMMARY["q1_scaling_synthetic"] = rows
    return df


# ---------------------------------------------------------------------------
# 6. Semantic retrieval
# ---------------------------------------------------------------------------
def tokens(s):
    return set(re.findall(r"[a-z0-9$,.]+", s.lower()))


def jaccard_sim(texts):
    T = [tokens(t) for t in texts]
    n = len(T)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = len(T[i] | T[j])
            S[i, j] = S[j, i] = len(T[i] & T[j]) / u if u else 0
    return S


def embedding_sim(texts):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        E = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        SUMMARY["embedding_backend"] = "sentence-transformers/all-MiniLM-L6-v2"
    except Exception as e:  # offline fallback so the pipeline still runs; NOT what the report should use
        from sklearn.feature_extraction.text import TfidfVectorizer
        E = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts).toarray()
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        SUMMARY["embedding_backend"] = f"TFIDF_FALLBACK ({type(e).__name__})"
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    return S


def topk_pairs(S, k, block=None):
    n = S.shape[0]
    pairs = set()
    for i in range(n):
        row = S[i].copy()
        row[i] = -np.inf
        if block is not None:
            row[~block[i]] = -np.inf
        valid = np.where(np.isfinite(row))[0]
        for j in valid[np.argsort(-row[valid])][:k]:
            pairs.add((min(i, j), max(i, j)))
    return pairs


def retrieval_experiment(df):
    mk_list = df.to_dict("records")
    n = len(mk_list)
    texts = df["question"].tolist()
    truth = {(i, j) for i, j in itertools.combinations(range(n), 2) if verify(mk_list[i], mk_list[j])[0]}
    total = n * (n - 1) // 2
    same_asset = np.array([[a["asset"] == b["asset"] for b in mk_list] for a in mk_list])
    sims = {"keyword (Jaccard)": (jaccard_sim(texts), None),
            "embeddings": (embedding_sim(texts), None),
            "embeddings + same-asset filter": (None, same_asset)}
    sims["embeddings + same-asset filter"] = (sims["embeddings"][0], same_asset)
    rows, cand_sets = [], {}
    for name, (S, block) in sims.items():
        for k in K_VALUES:
            P = topk_pairs(S, k, block)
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
    # error examples at k=5 for the report
    S_emb = sims["embeddings"][0]
    P5 = cand_sets[("embeddings", 5)]
    fps = sorted(P5 - truth, key=lambda p: -S_emb[p])[:8]
    fns = sorted(truth - P5, key=lambda p: S_emb[p])[:8]
    ex = {"false_positives": [{"a": texts[i], "b": texts[j], "cos": round(float(S_emb[i, j]), 3)} for i, j in fps],
          "false_negatives": [{"a": texts[i], "b": texts[j], "cos": round(float(S_emb[i, j]), 3),
                               "label": verify(mk_list[i], mk_list[j])[0]} for i, j in fns]}
    SUMMARY["q3_retrieval"] = {"n_markets": n, "total_pairs": total, "true_related_pairs": len(truth),
                               "label_counts": pd.Series([verify(mk_list[i], mk_list[j])[0] for i, j in truth]).value_counts().to_dict(),
                               "rows": rows, "error_examples_k5": ex}
    return out, cand_sets, truth


# ---------------------------------------------------------------------------
# 7. Real-data experiments (Q1 on real data, Q2, integration)
# ---------------------------------------------------------------------------
def real_experiments(df, cand_sets):
    mkts = df.to_dict("records")
    res = {}
    for mode in ("mid", "ask"):
        t0 = time.perf_counter(); ex, ev_ex = exhaustive_search(mkts, mode); t_ex = time.perf_counter() - t0
        G = build_graph(mkts)
        t0 = time.perf_counter(); gg, ev_gg = graph_search(mkts, G, mode); t_gg = time.perf_counter() - t0
        res[mode] = {"exhaustive_portfolios": ev_ex, "graph_portfolios": ev_gg,
                     "candidate_reduction": round(1 - ev_gg / ev_ex, 4) if ev_ex else None,
                     "opps_exhaustive": len(ex), "opps_graph": len(gg), "recall": recall(gg, ex),
                     "exhaustive_ms": round(1000 * t_ex, 2), "graph_ms": round(1000 * t_gg, 2),
                     "graph_unique_pairs": ev_gg // 4}
        pd.DataFrame(ex).to_csv(f"{OUT}/opportunities_{mode}.csv", index=False)
        # Q2 transaction costs
        tx_rows = []
        for f in TX_COSTS:
            o, _ = graph_search(mkts, G, mode, f)
            tx_rows.append({"price_mode": mode, "cost_per_position": f, "profitable_portfolios": len(o),
                            "mean_net_profit": round(float(np.mean([x["net"] for x in o])), 4) if o else 0.0})
        res[mode]["tx"] = tx_rows
        res[mode]["breakeven_quantiles"] = (pd.Series([o["breakeven_f"] for o in ex]).quantile([.1, .25, .5, .75, .9])
                                            .round(4).to_dict() if ex else {})
    pd.DataFrame(res["mid"]["tx"] + res["ask"]["tx"]).to_csv(f"{OUT}/q2_transaction_costs.csv", index=False)
    # Integration: retrieval -> verify -> graph -> search (mid prices, f=0)
    ex_ref, ev_ex = exhaustive_search(mkts, "mid")
    integ = [{"pipeline": "exhaustive search", "portfolios": ev_ex, "opps": len(ex_ref), "recall": 1.0 if ex_ref else None}]
    gg, ev = graph_search(mkts, build_graph(mkts))
    integ.append({"pipeline": "graph-guided (all verified relationships)", "portfolios": ev, "opps": len(gg), "recall": recall(gg, ex_ref)})
    for name in ("keyword (Jaccard)", "embeddings", "embeddings + same-asset filter"):
        for k in (5, 10):
            P = cand_sets[(name, k)]
            for cl in (False, True):
                g, ev = graph_search(mkts, build_graph(mkts, P, closure=cl))
                integ.append({"pipeline": f"{name}, k={k}" + (" + transitive closure" if cl else ""),
                              "portfolios": ev, "opps": len(g), "recall": recall(g, ex_ref)})
    for r in integ:
        r["candidate_reduction"] = round(1 - r["portfolios"] / ev_ex, 4) if ev_ex else None
    pd.DataFrame(integ).to_csv(f"{OUT}/integration.csv", index=False)
    SUMMARY["q1_real"] = {m: {k: v for k, v in res[m].items() if k != "tx"} for m in res}
    SUMMARY["q2_transaction_costs"] = res["mid"]["tx"] + res["ask"]["tx"]
    SUMMARY["integration"] = integ
    return res, integ


# ---------------------------------------------------------------------------
# 8. Plots
# ---------------------------------------------------------------------------
def plots(scal, retr=None, tx=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(scal["n"], scal["exhaustive_portfolios"], "o-", label="Exhaustive")
    ax.plot(scal["n"], scal["graph_portfolios"], "s-", label="Graph-guided")
    ax.set_yscale("log"); ax.set_xlabel("Number of markets"); ax.set_ylabel("Portfolios evaluated (log)")
    ax.set_title("Candidate portfolios vs. dataset size (synthetic)"); ax.legend(); fig.tight_layout()
    fig.savefig(f"{OUT}/fig_q1_scaling.png", dpi=200); plt.close(fig)
    if retr is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for name, g in retr.groupby("method"):
            axes[0].plot(g["k"], g["precision"], "o-", label=name)
            axes[1].plot(g["k"], g["recall"], "o-", label=name)
        for a, t in zip(axes, ("Precision", "Recall")):
            a.set_xlabel("k (neighbours per market)"); a.set_ylabel(t); a.set_title(f"Retrieval {t.lower()} vs. k")
        axes[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_q3_retrieval.png", dpi=200); plt.close(fig)
    if tx is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        for mode, g in tx.groupby("price_mode"):
            ax.plot(g["cost_per_position"], g["profitable_portfolios"], "o-", label=f"{mode} prices")
        ax.set_xlabel("Transaction cost per position ($)"); ax.set_ylabel("Profitable portfolios")
        ax.set_title("Effect of transaction costs"); ax.legend(); fig.tight_layout()
        fig.savefig(f"{OUT}/fig_q2_tx.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
def main():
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

    retr = tx = None
    if args.fetch or args.data:
        raw = fetch_polymarket() if args.fetch else load_raw(args.data)
        df = build_dataset(raw)
        SUMMARY["dataset"] = {"markets_after_parsing": len(df),
                              "by_asset": df["asset"].value_counts().to_dict() if len(df) else {},
                              "by_kind": df["kind"].value_counts().to_dict() if len(df) else {},
                              "markets_with_ask_prices": int(df["yes_ask"].notna().sum()) if len(df) else 0}
        print(f"\nParsed {len(df)} crypto threshold markets:", SUMMARY["dataset"])
        if len(df) >= 5:
            retr, cand_sets, truth = retrieval_experiment(df)
            print("\nRetrieval:\n", retr.to_string(index=False))
            res, integ = real_experiments(df, cand_sets)
            tx = pd.DataFrame(SUMMARY["q2_transaction_costs"])
            print("\nQ1 real:", json.dumps(SUMMARY["q1_real"], indent=1))
            print("\nQ2:\n", tx.to_string(index=False))
            print("\nIntegration:\n", pd.DataFrame(integ).to_string(index=False))
    plots(scal, retr, tx)
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(SUMMARY, f, indent=2, default=str)
    print(f"\nDone. Everything saved in ./{OUT}/  -> zip it and send summary.json + the PNGs.")


if __name__ == "__main__":
    main()