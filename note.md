# Deferred suggestions (to do later)

Collected 2026-12-16, after Phases 1-3 on 52 weeks.
Rule for every data/model change: decide it on principle or on **validation** data, never by looking at test results.

## Status (2026-12-17)

The headline results were **not** changed. Research items were answered by a separate robustness study
(`scripts/robustness.py` → [reports/robustness_report.md](reports/robustness_report.md), summary in
`docs/results.md` section 7).

| item | status | outcome |
|---|---|---|
| 1 stronger-signal scenario | done | `configs/scenario_strong_signal.toml`; hgt_only 0.206, LR 0.180, XGB 0.156 (random 0.125) |
| 3, 9 other data seeds, mean ± std | done | seeds 7 and 123 through the full pipeline; the best model changes with the seed |
| 4, 19 visible stockouts | done | `configs/scenario_low_stock.toml`: facility shortfalls 1 → 24 of 200 suppliers; still no customer loss |
| 7, 16 unreliable model selection | done, not fixed | rolling-origin over 3 validation windows changes picks but still cannot find the test-best variant |
| 8 week bootstrap | done | `bootstrap_ci(..., groups=)` + test; with 6 weeks the week intervals were not wider |
| 10, 17 calibration | done | Platt on validation weeks; ECE 0.397 → 0.066 (≤ 3 wk); API `calibrated` field + Supplier risk column |
| 11 region features | done | dropping them raises val and test for all 3 models (e.g. LR test 0.158 → 0.194); recommended for a next version |
| 18 GRU overfitting | done | dropout 0.5 and hidden 16 tried: no clear gain |
| 12, 39 first git commit | done | first commit on `master` |
| 15, 26 harmless warnings | done | filtered in `pyproject.toml` |
| 25 flat upstream risk | done | `/inventory` adds `upstream_risk_percentile`; the Inventory page shows it |
| 28, 45 frontend tests | done | 7 `node:test` tests (`npm test`); the tour steps moved to `tourSteps.ts` and are checked |
| 30 bundle size | done | pages lazy-loaded; largest chunk about 380 kB (charts) |
| 31 slow first load | done | latest week scored in the background at start-up |
| 33 lint warnings | done | `useApi` rewritten; 0 warnings |
| 36 stored run fills the form | done | |
| 37, 38 screenshots and docs | done | all 9 screenshots retaken; docs updated |
| 42 trace cost | done | `/gnn/trace` results cached (bounded) |
| 2, 6, 20, 21, 23, 24 | future work | each needs a data redesign or deployment; listed in `docs/limitations.md` |
| 40 Liquid Crystal font | waiting on you | needs a font file with a licence you can verify |
| 5, 13, 14, 22, 27, 29, 32, 34, 35, 41, 43, 44 | information only | nothing to do |

## Data generator (Phase 1)
1. **Second scenario with stronger warning signals.** Add `precursor_strength = 2.0` as a separate config
   (keep 1.0 as the main result) and report "weak vs strong signal" for baselines and GNNs. Today the
   baselines reach test PR-AUC 0.16-0.18 vs 0.125 random, because disruption starts are mostly random.
2. **Contagion is rarely the main cause** (9 of 424 events). If graph effects should be stronger, raise
   `w_contagion` a little, but carefully: the generator sits near a tipping point where shortages
   cascade into runaway over-ordering (see comment in `configs/default.toml`).
3. **Defaults were tuned on seed 42 only.** Generate a few other seeds and check that the disruption rate and
   positive rate stay in a sensible range (the validator already checks 1-40%).
4. **Visible stockouts for the Phase 6 demo.** Facilities hold 18-29 days of cover, so supplier
   disruptions almost never reach customers (stockout weeks ~0.2%). Lower `inventory.target_cover_weeks`
   (e.g. `[0.5, 1.0]`) for a demo scenario.
5. **Known simplifications to mention in the report:** no factory production-capacity limit, unmet orders
   are lost (not backlogged), single product, static network, order cap of 1.5 x planned demand.

## Graph (Phase 2)
6. **Dynamic network.** Analytics and edges assume the network never changes. Fine for now; a future
   version could add/remove supplier links over time.

## Baselines and evaluation (Phase 3)
7. **Unreliable model selection.** Validation weeks 35-40 are a quiet period (75 positives, 6.2%), so
   validation PR-AUC barely changes across hyperparameters (Logistic Regression picked C at both ends of
   its grid). Options: rolling-origin / time-series cross-validation over several validation windows, or a
   longer validation period. Do not just widen the grid.
8. **Bootstrap over weeks, not rows.** Rows from the same week are correlated, so the current 95% intervals
   are somewhat too narrow. Switch to resampling whole weeks once the test set has ~10+ weeks.
9. **Multiple seeds.** Repeat with several model seeds (and ideally data seeds) and report mean +/- std.
10. **Probability calibration.** Class weighting inflates predicted probabilities (Brier ~0.23-0.25).
    If probabilities are shown in the dashboard, calibrate on validation (Platt or isotonic).
11. **Region one-hot features learn period-specific shocks.** Models memorise which regions were shocked in
    training weeks, which does not transfer to later weeks. Try an ablation without region features.

## Project hygiene
12. **Nothing is committed to git yet.** Make a first commit of Phases 1-3 (data/ and artifacts/ are
    gitignored and reproducible).
13. **README.md and docs/METHOD.md** (planned for Phase 9): setup, commands, method, results, viva notes.
14. **PostgreSQL** runs via Docker (Phase 7); decision on Docker vs native install still to confirm.
15. The `torch.jit.script is deprecated` FutureWarning comes from inside PyTorch Geometric; harmless.

## Temporal model (Phase 5)
16. **Validation and test disagree on the temporal variants.** On validation the GRU models score higher
    (hgt_gru 0.140 vs hgt_only 0.114 PR-AUC at h=3); on test it reverses (0.162 vs 0.187). Picking a model by
    validation would choose the worse one. Same root cause as item 7: fix with rolling-origin validation.
17. **Predicted probabilities are squeezed into ~0.5-0.6** (pos_weight pushes them up, weak signal keeps them
    together). Rankings still work, but the dashboard should show risk rank or calibrated risk (item 10),
    not raw probability, as a percentage.
18. **Most temporal runs peak at epoch 1-6**: the models overfit training-period patterns quickly. Options:
    stronger dropout, smaller hidden size, or freezing a pretrained Phase 4 encoder (only the GRU trains).

## Simulation (Phase 6)
19. **Buffers hide almost every disruption.** At week 51 a complete 4-week outage causes a factory shortfall
    for only 1 of 200 suppliers (SUP_0025) and never reaches customers; an 8-week outage hits 13 suppliers'
    factories, still no customer loss (warehouse + distributor stock absorbs it). Same cause as item 4.
20. **No stock rebuilding after recovery**: nodes keep ordering normal demand, so a drained factory stays
    near zero once the supplier is back (it no longer runs short, but has no buffer). An order-up-to policy
    was tried and removed: it silently re-routed orders to other suppliers, which hid the disruption and made
    the alternative-supplier scenario meaningless. If added back, apply it only in the mitigated scenario.
21. **Cost is an assumed index** (no prices in the data): 1 + cross-region premium + holding cost x lead
    weeks + defect rate. Adding a unit_cost column to the generator would make it data-driven, but means
    regenerating data and retraining Phases 3-5.
22. Factories, warehouses and distributors have **no capacity limits** in the data, so only supplier capacity
    and inventory constrain flow.

## API (Phase 7)
23. **No authentication or rate limiting.** Fine for a local demo (server and database bind to 127.0.0.1);
    needed before any public deployment.
24. **Database schema is created with create_all, no migrations.** Add Alembic if the table changes.
25. **upstream_gnn_risk on /inventory is nearly flat (~0.53-0.54)** because GNN probabilities are squeezed
    (item 17). Show it as a rank or drop it if it does not help the dashboard.
26. Test warning "use httpx2 with starlette.testclient" is a deprecation notice from Starlette; harmless.
27. Start: `docker compose up -d db`, then
    `DATABASE_URL=postgresql+psycopg://supplygraph:supplygraph-dev@localhost:5432/supplygraph uv run uvicorn supplygraph.api.app:app`.
    Without DATABASE_URL the API uses a local SQLite file (artifacts/api.sqlite).

## Dashboard (Phase 8)
28. **No frontend tests.** Verified by hand in Chrome against the live API + PostgreSQL (all six tabs, a new
    simulation run, error state with API stopped, Retry, invalid supplier, 390 px width). Add Vitest +
    Testing Library for `api.ts` error mapping and the Simulation page if time allows.
29. **Dark theme only.** Navy / moon-white / safety-orange, `color-scheme: dark` forced; there is no light mode.
30. **Bundle is ~970 kB (290 kB gzip)** in one chunk (recharts + React Flow). Fine locally; code-split pages
    with `React.lazy` before hosting.
31. **First load of a week takes a few seconds** while the API scores all suppliers (then cached).
32. The full-network view (520 nodes) is dense; it is for orientation. Click a node to trace downstream.
33. Lint (oxlint) reports 4 `set-state-in-effect` warnings (reset/fetch patterns); no errors.
34. Start: API as in item 27, then `cd frontend && npm run dev` and open http://localhost:5173
    (Vite proxies `/api` to port 8000; override with `SUPPLYGRAPH_API`).

## Audit and documentation (Phase 9)
35. **`scripts/e2e_check.py` writes one simulation run per execution** into the database (by design: it proves
    store + read-back). Clear the `simulation_runs` table before a demo if the list gets long.
36. **Opening a stored run on the Simulation page does not fill the form** (supplier box stays empty, so
    "Run simulation" is disabled until a supplier is typed). Cosmetic; fill the form from `inputs` if wanted.
37. Screenshots in `docs/screenshots/` were taken with headless Chrome on the seed-42 artifacts; retake them
    after any retraining so numbers in the docs and pictures agree.
38. Docs quote numbers from `reports/*.md` and `artifacts/metrics/*.json`; after retraining, update
    `docs/results.md`, `docs/demo.md` and the README table (the audit only checks the metric files, not the docs).
39. Nothing is committed to git yet. `data/` and `artifacts/` are git-ignored on purpose (rebuild with the
    Quick start commands, about 10 minutes).

## Frontend restyle

40. **Liquid Crystal font file is not bundled.** Its licence could not be verified (the free "LiquidCrystal"
    is old shareware with an unknown licence; the Microsoft/ITC "LCD" face is commercial). Put a licensed
    `LiquidCrystal.woff2` (or `.ttf` / `.otf`) in `frontend/public/fonts/`; until then figures and titles fall
    back to Cascadia Mono / Consolas. Retake `docs/screenshots` after adding it.
41. The tier colours were re-picked so none is orange (orange is reserved for alerts and the key figure);
    they pass the dataviz palette validator on the navy card surface `#0f1a2e`.

## GNN live page and guided tour

42. `/gnn/trace` re-runs the model once per in-neighbour (occlusion), so it costs about 0.1 s per call on CPU;
    the page calls it once per week during playback. Fine locally, cache it before hosting.
43. Occlusion influence is tiny for the suppliers checked (|Δp| ≤ 0.0002 for SUP_0028 and SUP_0090): the
    trained model barely uses neighbour messages. The page states this; it is consistent with the evaluation.
    Attention weights are not shown because PyG's HGTConv does not return them; occlusion was used instead.
44. The guided tour is built in-house (no new dependency). Steps live in `frontend/src/components/tourSteps.ts`;
    each targets a `data-tour="…"` attribute, so renaming a panel means updating its step.
45. No automated frontend tests cover the tour or the animations; they were checked by hand in headless Chrome.
