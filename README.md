# Semantic Market Linking and Graph-Based Arbitrage Detection in Prediction Markets

CS 4100 (Artificial Intelligence), Fall 2026. Team: Arielle Bello, Tanvi Agarwal.

This project pulls crypto price-threshold markets from Polymarket, labels logically related pairs with
rule-based verification, compares keyword and embedding retrieval for finding candidate pairs, and checks
which two-position portfolios are priced inconsistently (theoretical arbitrage) under a range of transaction costs.

## Contents

| Path | What it is |
|---|---|
| `arb_project.py` | The full pipeline: data fetch, parsing, verification, retrieval, graph search, transaction costs, plots |
| `final_report.pdf`, `final_report.docx` | Final report |
| `results/` | All outputs from the run described below |
| `requirements.txt` | Python package versions used |

## How to run

```bash
pip install -r requirements.txt
python arb_project.py --fetch          # fetch a fresh Polymarket snapshot and run everything
python arb_project.py --data results/raw_snapshot_2026-12-18T22-30Z.json  # rerun our exact snapshot
python arb_project.py                  # synthetic experiments only
```

A full run takes under a minute. All outputs go to `./results/`. The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` model
. The script prints `PASS`/`FAIL` for 8 correctness tests (T1 to T7, with T1 checked at two cost levels).

## Outputs in `results/`

| File | Contents |
|---|---|
| `raw_snapshot_<timestamp>.json` | Raw Gamma API response for the crypto events endpoint (4,587 markets) |
| `markets_clean.csv` | 845 parsed markets: asset, kind, strike(s), settlement timestamp, mid prices, ask prices |
| `correctness_tests.csv` | Results of the 8 correctness tests |
| `q1_scaling_synthetic.csv` | Synthetic scaling: portfolios evaluated, reduction, recall, runtimes at n = 10 to 400 |
| `q3_retrieval.csv` | Precision, recall, F1, pairs retained, and reduction for each method and k |
| `integration.csv` | Retrieval, verification, graph, and search pipeline compared with exhaustive search |
| `q2_transaction_costs.csv` | Profitable portfolios and mean net profit at each cost, for mid and ask prices |
| `opportunities_mid.csv`, `opportunities_ask.csv` | Every profitable portfolio found by exhaustive search at each price type |
| `summary.json` | All summary numbers: filter counts, timings, embedding backend, retrieval error examples |
| `fig_pipeline.png` | Diagram of the pipeline with the counts from the run |
| `fig_data_overview.png` | Markets by asset and by question type |
| `fig_example_ladder.png` | Real prices for one group of markets (the one with the largest opportunity) |
| `fig_graph_example.png` | Relationship graph for that group, profitable pairs in red |
| `fig_q1_scaling.png` | Portfolios evaluated vs. number of markets (synthetic) |
| `fig_q2_tx.png`, `fig_q2_breakeven.png` | Profitable portfolios vs. cost, and break-even cost per opportunity |
| `fig_q3_retrieval.png` | Retrieval precision and recall vs. k |
| `fig_integration.png` | Portfolios checked vs. opportunities kept for each pipeline |

## Method notes

- **Labels:** `verify()` labels a pair as implies, mutually exclusive, or equivalent using only parsed fields
  (asset, kind, strike, settlement timestamp, event group). It does not use text, so labels do not depend on retrieval.
- **Prices:** mid prices are Polymarket's displayed outcome prices. Ask prices are the best YES ask and 1 minus the
  best YES bid. Order-book depth was not checked.
- **Data:** one snapshot, collected 2026-12-18 at 22:30 UTC. Results describe that moment only.

## Caveats

- The opportunities are theoretical pricing inconsistencies. Only 6 survive ask prices at zero cost, and none survive a $0.005 cost per position.
- Embeddings are computed from the market question text only.
- macOS's math library can raise harmless floating-point warnings during the embedding similarity step. The code
  silences them and checks that every similarity score is a real number.
- The raw snapshot is about 17 MB and is kept so that the results can be reproduced without refetching.
