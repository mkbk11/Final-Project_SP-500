# Historical delivery verification

These notes describe the original standalone packages and the November 2026 checkout. For the current layout and launch commands, see [the README](../README.md).

## Windows snapshot sync (2026-11-29)

- All 56 manifest paths exist and are tracked. The 36 previous SHA256 failures
  were caused solely by Git converting LF text to CRLF in this Windows checkout;
  their LF-normalized hashes exactly match the original manifest. No source
  values, images, raw prices or experimental results were changed.
- The latest saved Notebook 04 classification run and Notebook 05 regression run
  agree with the corresponding Web comparison tables on every common numeric
  column, with maximum absolute difference zero.
- `--sync-snapshot` rebuilt the manifest from committed assets at local `f5af3fa`;
  GitHub's equivalent source tree is `cb68003`. The published manifest points
  to that accessible remote commit. `--verify` passed all 56. A modified metric
  value still changes the digest.
- Streamlit AppTest rendered the entrypoint, all three pages and all nine
  research chapters with no app errors. The local environment blocked loopback
  socket access (WinError 10013), so an HTTP/browser smoke test was unavailable.
  The historical browser review below belongs to the earlier delivery.
- The local Python environment lacks pytest, and package installation was
  blocked by the network proxy. The full pytest suite was not rerun here.

Verified on 2026-11-29 using Python 3.12.14 on macOS, with the direct dependency
versions pinned in requirements.txt. No model training or inference was executed.

## Automated checks

`python -m pytest web/tests -q` in the standalone delivery project:

```text
17 passed in 40.98s
```

Coverage includes:

- Exact effective split counts: classification 3,593 / 448 / 449; regression
  6,020 / 751 / 752. Partition settlement/entry boundaries are enforced.
- Random assignment seeds 42 and 51 reproduce the saved class proportions and
  future-training-label audit, while each set remains date-sorted.
- Historical feature values do not change when later market observations are removed.
- Strict >0.002 class labeling at the exact boundary.
- Buy & Hold on the original 752 intervals reproduces saved total return,
  maximum drawdown, Sharpe and execution count within 1e-10 absolute tolerance.
- Actual-capital fees, continuous holding, cash periods, final liquidation,
  gap exits, initial-equity drawdown, zero-trade/zero-volatility cases,
  capital scaling, completed-round-trip win rate, and invalid input rejection.
- Date/label/probability validation and invariant ROC-AUC/AP across thresholds.
- All three pages, all nine research chapters, EDA subviews, random/chronological
  controls, regression control results, sparse Bear-state results, saved fee and
  cohort selection, and capital-form submission render without app exceptions.
- Optional probability controls and paired-window comparison work with isolated,
  in-memory test fixtures. DDQN replay rejects a shortened fresh-start interval.
  These fixtures are not registered or bundled as research data.

## Browser review

- Desktop: 1280 × 720; verified sidebar navigation, KPI cards, real Plotly charts,
  timing-audit interaction, research chapter display and the trading view.
- Narrow viewport: 390 × 844; verified two-column KPI wrapping, readable headings,
  automatic sidebar collapse and no document-level horizontal overflow
  (scrollWidth = innerWidth = 390). Temporary viewport override was reset.
- Theme and logo are local assets; no image-generation service is needed.
- Desktop and mobile preview images are included in the delivery's previews/ folder.

## Source preservation

- Local original checkout: all 82 originally tracked files retained their SHA256.
  Only web/ was added to that checkout; no remote push or checkout replacement.
- ZIP source snapshot: all 91 tracked files from commit
  b1e8179458dc3bd6f257f8dd8da50f861ddfbd7b are included unchanged.
- The web manifest verifies 56 mandatory source assets. Market files and saved
  experiment values are immutable. Display-label translations do not edit CSVs.

## Explicit limits

The source snapshot does not contain original per-date model probabilities,
regression predictions, DDQN positions/weights, or daily regime assignments.
Live model backtests and threshold interaction therefore remain unavailable until
genuine original files are registered. Existing model comparisons are saved
historical results, not newly computed trades. A static curve is never digitized
or replaced by a made-up time series.

Linux/cloud dependency installation has not been executed in this local macOS
verification. Cloud instructions are provided; no site has been deployed.
