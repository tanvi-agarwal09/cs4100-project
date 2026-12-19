# Checking the search results

Run `python search_audit.py` from the repository root with the dependencies in
`requirements.txt` installed. Use the original December 18 snapshot and CSVs.
This script reads the saved files without downloading a model or replacing any results.
Run with assertions enabled (the default). An assertion failure means a comparison
did not match. The checks reuse the project's payoff function, so they test consistency
and sensitivity to the constraints. They cannot certify the original settlement rules.

## Which comparisons can we skip?

The verifier requires equal asset and end time to the minute. Splitting 845 markets
into 53 groups leaves 9,916 of 356,590 pairs to verify. Compare the directed edges
and their labels against the full graph. Both produce 6,585 linked unordered pairs
and 26,340 portfolio evaluations. The script checks the market IDs and sides of
every zero-cost result against exhaustive search and the saved CSVs. It checks counts
at every other cost.

## What happens at the strike?

The original verifier treats 18 pairs as equivalent. For these pairs one description
requires a price strictly above the strike, while the other awards a tie to the upper
bracket. Strictly above implies at least the strike. The reverse fails at equality.
The script re-evaluates these pairs with that single direction and checks that the
alternative portfolios are a subset of the originals.

| Price | Original at zero cost | With equality handled | With equality and $0.005 per leg |
| --- | ---: | ---: | ---: |
| Displayed | 258 | 245 | 3 |
| Estimated ask | 6 | 6 | 0 |

This check recognizes two phrases in this snapshot. Other settlement terms, timing
and order-book depth would require separate verification.

## Why can Jaccard counts change on another computer?

At k = 5, 791 of 845 questions have more than five neighbors at or above the fifth
score. NumPy's default sort can return different members of a tie on different CPUs.
The script prints the local count before closure. The saved run gave 77 flags.
An x86 Linux rerun gave 84. Both recovered fewer than MiniLM's 105.

For the verification run on x86 Linux, the following reproduced the saved count
with NumPy 2.1.3. This setting is specific to the test machine. Skip it on macOS.

```sh
NPY_DISABLE_CPU_FEATURES=AVX512F,AVX512_SKX,AVX2 python search_audit.py
```

To repeat the full experiment, run the command below **in a separate copy**.
It regenerates the CSVs and plots. Check that the embedding backend in
`results/summary.json` is `sentence-transformers/all-MiniLM-L6-v2`.

```sh
python arb_project.py --data results/raw_snapshot_2026-12-18T22-30Z.json
```

Using the same x86 setting for that command on the test machine (Python 3.12,
CPU PyTorch 2.8.0 and the pinned dependencies) reproduced the non-timing fields
in all eight CSVs. The report uses the original macOS timings. A future run could
use market ID as an explicit secondary sort key and regenerate all retrieval tables.
