# Limitations

Stated plainly so they can be discussed in the report and the viva. Items marked *(fixable)* have a concrete
next step in [note.md](../note.md).

## Data
1. **Synthetic only.** All results describe a simulator written for this project. They say nothing about
   accuracy on a real supply chain. The simulator's rules (logistic hazard, fixed order shares, seasonal demand)
   are simplifications chosen by the author, and models may learn those rules rather than real behaviour.
2. **Weak, deliberately hidden signal.** Disruption causes (financial health, regional shocks) are hidden and only
   noisy indicators are observed (`precursor_strength = 1.0`). This caps every model at about 1.3-1.5x random
   PR-AUC. A stronger-signal scenario (2.0) was proposed and deliberately **not** run, so that the data design
   was not tuned on test results *(fixable: run it as a second, pre-declared scenario)*.
3. **One seed of data.** All models were trained on the dataset from seed 42. Other seeds pass validation but
   were not used for training *(fixable)*.
4. **Fixed network.** No suppliers join or leave; edges never change. Real networks evolve.
5. **Weak contagion.** Only 9 of 424 events are mainly caused by contagion, so the graph has little cascade
   signal to learn from; this limits what a GNN can add over tabular models.
6. **No prices, no facility capacity.** Cost in the alternative ranking is an assumed index; only supplier
   capacity and stock constrain the simulation.

## Evaluation
7. **Small test set.** 1,200 test rows with 150 positives at h = 3 (49 at h = 1). Confidence intervals overlap
   for every pair of models; differences inside them are not meaningful.
8. **Bootstrap intervals resample rows,** but rows of the same week are correlated, so the intervals are somewhat
   too narrow *(fixable: block bootstrap by week)*.
9. **Unreliable model selection.** The validation period is quiet (75 positives, 6.2 %) and its rankings were
   reversed on test (HGT+GRU best on validation, worst-but-one on test). One validation window is not enough
   *(fixable: rolling-origin validation)*.
10. **Three training seeds** give only a rough estimate of variance.
11. **Uncalibrated probabilities.** Class weighting moves predictions to about 0.5-0.6. They are shown and should be
    used as a **ranking**, not as real probabilities *(fixable: Platt or isotonic calibration on validation)*.

## Models
12. **The GNN does not beat the baselines** on this data, and the GRU does not beat a single-snapshot HGT.
    This is reported as a result, not hidden.
13. **HGTConv ignores edge features** (order share, lead time); relation types carry edge meaning instead.
14. **No explainability for the GNN** (attention weights or GNNExplainer were not implemented); feature importance
    exists only for the baselines.
15. **The served model (`hgt_gru` seed 0) is not the best on test.** It was fixed as the main model before testing;
    switching after seeing test results would be test-set selection.

## Simulation
16. **Deterministic and rule-based.** No uncertainty bands; a single demand level (the chosen week) held constant.
17. **Nobody reacts in the disrupted scenario** (no re-ordering, no rerouting), and drained stock is not rebuilt
    after recovery; the mitigated scenario is the only reaction modelled.
18. **Alternative-ranking weights** (0.40/0.25/0.20/0.15) are design choices, not fitted to data.
19. **Strong buffers.** With 1.5-3 weeks of target stock cover, most single-supplier outages do not reach customers
    within the horizon; this is a property of the generated data.

## System
20. **No authentication or rate limiting;** the API and database bind to 127.0.0.1 for local demonstration only.
21. **No database migrations** (tables created with `create_all`).
22. **Few frontend tests:** 7 `node:test` tests cover API error mapping, formatters and the tour targets; pages,
    the tour and the animations were checked by the end-to-end script and by hand. Pages are code-split
    (largest chunk about 380 kB, the charting library). One fixed dark theme (no light mode).
23. **First request for a week takes a few seconds** while all suppliers are scored (cached afterwards; the latest
    week is scored in the background at start-up).
