# Results

**Every number on this page was produced by the code in this repository on the synthetic dataset
(seed 42).** None of it is real-world validation. It shows how the methods behave on a simulator whose
disruptions are, by design, only weakly predictable from what can be observed.
The full generated reports are [reports/experiment_report.md](../reports/experiment_report.md) (Phases 3-4) and
[reports/temporal_report.md](../reports/temporal_report.md) (Phase 5). The Phase 9 audit confirms that the
numbers in `artifacts/metrics/*.json` equal the values recomputed from the saved test predictions, and that
every saved model reproduces those predictions.

## 1. Task and evaluation set

Predict, for every supplier at week *t*, whether a new disruption starts in weeks *t+1..t+h*.

| split | weeks | rows | positives (h = 3) | positive rate |
|---|---|---|---|---|
| train | 0-32 | 6,600 | 840 | 12.7 % |
| validation | 35-40 | 1,200 | 75 | 6.2 % |
| test | 43-48 | 1,200 | 150 | 12.5 % |

Weeks 33-34 and 41-42 are purge gaps. All models are scored on the **same 1,200 test rows**, evaluated once.
PR-AUC of a random ranking equals the positive rate (0.125 at h = 3), so it is the reference line.
Brackets are 95 % bootstrap intervals over rows (1,000 resamples).

## 2. Phases 3-4: baselines vs heterogeneous GNN (h = 3)

| model | features | test PR-AUC [95 % CI] | ROC-AUC | precision | recall | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | tabular | 0.158 [0.129, 0.204] | 0.572 | 0.161 | 0.300 | 0.210 |
| Logistic Regression | tabular + graph metrics | 0.175 [0.136, 0.229] | 0.536 | 0.144 | 0.420 | 0.214 |
| XGBoost | tabular | 0.163 [0.129, 0.213] | 0.555 | 0.155 | 0.420 | 0.226 |
| XGBoost | tabular + graph metrics | 0.166 [0.132, 0.218] | 0.568 | 0.197 | 0.307 | 0.240 |
| HGT seed 0 | heterogeneous graph | 0.149 [0.122, 0.191] | 0.554 | 0.153 | 0.320 | 0.207 |
| HGT seed 1 | heterogeneous graph | 0.182 [0.144, 0.238] | 0.607 | 0.185 | 0.207 | 0.195 |
| HGT seed 2 | heterogeneous graph | 0.189 [0.151, 0.251] | 0.594 | 0.178 | 0.533 | 0.267 |
| **HGT mean ± std** | | **0.173 ± 0.018** | 0.585 ± 0.022 | 0.172 | 0.353 | 0.223 ± 0.031 |
| random ranking | | 0.125 | 0.500 | | | |

Test confusion matrices (threshold = max-F1 on validation):

| model | TN | FP | FN | TP |
|---|---|---|---|---|
| LR tabular | 816 | 234 | 105 | 45 |
| LR tabular + graph | 674 | 376 | 87 | 63 |
| XGBoost tabular | 706 | 344 | 87 | 63 |
| XGBoost tabular + graph | 862 | 188 | 104 | 46 |
| HGT seed 0 | 785 | 265 | 102 | 48 |
| HGT seed 1 | 913 | 137 | 119 | 31 |
| HGT seed 2 | 680 | 370 | 70 | 80 |

HGT architecture search (seed 0, validation PR-AUC): hidden 32 / 1 layer 0.115 (selected, 33,912
parameters); 32 / 2 layers 0.115; 64 / 1 layer 0.106; 64 / 2 layers 0.100.

**Reading:** every model beats random ranking (PR-AUC 1.2-1.5x the positive rate), but the confidence
intervals of all models overlap heavily. The HGT's mean (0.173) is in the same range as the best baseline
(0.175), and its seed-to-seed spread (0.149-0.189) is as large as the differences between models. On this
data the GNN is **not** shown to be better than the baselines.

## 3. Phase 5: temporal model (HGT + GRU) and ablations

Test PR-AUC, mean ± std over 3 seeds (lift over random in brackets):

| variant | what it tests | h = 1 | h = 2 | h = 3 |
|---|---|---|---|---|
| random ranking | | 0.041 | 0.083 | 0.125 |
| **hgt_only** | HGT on week *t* only | **0.069 ± 0.010** (1.69x) | **0.123 ± 0.012** (1.48x) | **0.187 ± 0.011** (1.50x) |
| gru_no_graph | GRU on raw features, no graph | 0.059 ± 0.003 (1.45x) | 0.113 ± 0.004 (1.35x) | 0.175 ± 0.006 (1.40x) |
| hgt_raw_w1 | HGT + raw features, no history | 0.057 ± 0.004 (1.40x) | 0.106 ± 0.004 (1.28x) | 0.170 ± 0.010 (1.36x) |
| hgt_gru_w8 | HGT + GRU, 8-week window | 0.056 ± 0.005 (1.38x) | 0.113 ± 0.005 (1.35x) | 0.169 ± 0.008 (1.35x) |
| hgt_gru (main) | HGT + raw + GRU, 4 weeks | 0.055 ± 0.006 (1.34x) | 0.110 ± 0.009 (1.32x) | 0.162 ± 0.012 (1.30x) |
| hgt_gru_no_raw | HGT + GRU without raw skip | 0.045 ± 0.005 (1.09x) | 0.097 ± 0.007 (1.16x) | 0.154 ± 0.010 (1.24x) |

Paired comparison by seed (HGT+GRU minus HGT-only, test PR-AUC):

| horizon | per-seed differences | mean ± std | seeds where HGT+GRU is better |
|---|---|---|---|
| h = 1 | -0.020, -0.007, -0.017 | -0.014 ± 0.005 | 0 / 3 |
| h = 2 | -0.030, -0.005, -0.006 | -0.014 ± 0.012 | 0 / 3 |
| h = 3 | -0.047, -0.024, -0.006 | -0.025 ± 0.017 | 0 / 3 |

**Reading:**
* Adding the GRU over past snapshots **did not help**: HGT+GRU is below HGT-only at every horizon in every seed.
  The validation ranking was the opposite (HGT+GRU 0.140 vs HGT-only 0.114 at h = 3), which shows how
  unreliable model selection is on a 75-positive validation period.
* A likely reason is the simulator: a disruption start depends mostly on the *current* hidden state
  (financial health, regional shock), so older weeks add parameters and noise more than signal.
* Removing the raw-feature skip connection hurts most (lowest at all horizons).
* Graph vs no graph (hgt_raw_w1 0.170 vs gru_no_graph 0.175 at h = 3) is inside one standard deviation.

The **dashboard and API serve `hgt_gru` seed 0** because it was the planned main model and was chosen before
the test set was evaluated. Swapping in `hgt_only` is one environment variable (`SUPPLYGRAPH_MODEL`); doing it
because of these test results would be test-set selection and should be reported as such.

## 4. Phase 6: deterministic disruption simulation (demo scenario)

SUP_0028 (the supplier with the largest demand exposure, 987 units/week reaching 63 customers), complete
outage for 56 days, starting from snapshot week 51, 84-day horizon:

| outcome over 84 days | normal | disrupted | mitigated (alternatives) |
|---|---|---|---|
| facility orders unserved (units) | 0.0 | **1,464.7** | 92.9 |
| customer demand unmet (units) | 0.0 | 0.0 | 0.0 |
| facilities stocking out | 0 | 1 (FAC_0027) | 1 |
| first stock-out | none | day 60 | day 69 |

* FAC_0027 depends on SUP_0028 for 36.3 % of its supply. Its static estimate of days to stock-out is 46.5
  days; the simulation gives day 60 because goods already in transit keep arriving.
* Alternatives recover 1,371.8 of 1,464.7 unserved units (-94 %). 8 alternatives were used, re-sourcing 192 of
  the 1,076 units/week lost.
* Customers are not affected inside 84 days because downstream stock (21-29 days of cover) absorbs the gap.
* A 40 % capacity cut on SUP_0028 costs only 30 % of its supply (it has spare capacity).
* Scan of all suppliers (Phase 6): with 4-week outages only SUP_0025 causes a factory shortfall; with 8-week
  outages 13 suppliers do.

The GNN probability for the same supplier (shown separately, not used by the simulation): P(start within
3 weeks) = 0.541, rank 58 of 200 at week 51.

## 5. Software verification (last full run 2026-12-17)

| check | result |
|---|---|
| unit and integration tests (`pytest`) | **98 passed** (generator 11, graph 18, baseline 9, HGT 9, temporal 9, simulation 15, API 27) |
| raw data validator | 34 / 34 |
| byte-identical regeneration (seed 42) | 10 / 10 files |
| project audit (`scripts/audit.py`) | **39 / 39**: data, graph tensors (50/50), train-only scaling, leakage, 25 checkpoints reproduce their saved predictions, metrics recomputed |
| end-to-end against the running stack (`scripts/e2e_check.py`, PostgreSQL) | **28 / 28**: all 17 routes, API risk = local inference, simulation stored and read back, 6 invalid inputs rejected, frontend + proxy |
| frontend | 7 / 7 `npm test`; production build and type-check pass; lint: 0 errors, 0 warnings; manual browser walkthrough of all 7 tabs, error state and 390 px layout |

## 6. What can and cannot be claimed

Can be claimed:
* A complete, reproducible pipeline from synthetic data to a heterogeneous GNN, a temporal GNN, a
  deterministic what-if simulator, an API and a dashboard, with leakage controls that are tested.
* On this simulator all learned models find a weak but real signal (PR-AUC about 1.3-1.5x random).
* The simulation quantifies downstream exposure, time to stock-out and the value of alternatives.

Cannot be claimed:
* Any real-world accuracy.
* That the GNN or the temporal GNN beats the baselines: differences are inside the uncertainty.
* Calibrated raw probabilities: class weighting pushes predictions to about 0.5-0.6; use them as a ranking, or use
  the Platt-calibrated values added in section 7.

## 7. Robustness study (run after the headline results)

These checks were run after sections 2-3 were fixed, and they do **not** replace them: picking a new headline model
from test results would be test-set snooping. Full tables: [reports/robustness_report.md](../reports/robustness_report.md).
Rebuild: `bash scripts/run_scenario.sh <name> <config> [seed]` for each extra dataset, then
`uv run python scripts/robustness.py`.

| question | what was measured | answer |
|---|---|---|
| Is model selection reliable? (note 7, 16) | pick hyperparameters / variant by the mean of three validation windows (weeks 21-26, 27-32, 35-40) instead of one | Not on this data. The pick changes for 3 of 4 baselines (test moves -0.020 to +0.006). For the temporal family, rolling-origin picks `hgt_gru_dropout05` (test 0.161 ± 0.013), while `hgt_only`, best on test (0.187), has the lowest mean validation score of all 8 variants. |
| Does more regularisation help the GRU? (note 18) | dropout 0.5; hidden size 16; 3 seeds each | No clear gain: 0.161 ± 0.013 and 0.171 ± 0.017 vs 0.162 ± 0.012. |
| Do region features hurt? (note 11) | drop the six `region_*` one-hot columns | Yes. Test PR-AUC rises for all three models: LR 0.158 → 0.194, XGBoost 0.163 → 0.180, HGT+GRU 0.162 ± 0.012 → 0.193 ± 0.016. Validation also rises slightly (0.110 → 0.117, 0.121 → 0.126, 0.140 → 0.143), so a validation-based decision would agree. The models memorise which regions were shocked in the training weeks. A next version should drop them; the headline keeps them as pre-registered. |
| Are the intervals too narrow? (note 8) | bootstrap whole test weeks instead of rows (`bootstrap_ci(..., groups=week)`) | With only 6 test weeks the week intervals were not wider than the row intervals. Both agree that gaps of 0.01-0.03 between models are inside the noise. |
| Can the probabilities be calibrated? (note 10, 17) | Platt scaling of `hgt_gru` seed 0, fitted on validation weeks only | Yes, ranking unchanged. At ≤ 3 weeks: mean prediction 0.522 → 0.060 (observed rate 0.125), Brier 0.266 → 0.113, ECE 0.397 → 0.066. Calibrated values run low because validation was quieter (6.2 % positives) than test (12.5 %). The API returns them as `calibrated` and the Supplier risk page shows them. |
| Do outages show up with less stock? (note 4, 19) | every supplier in turn loses all capacity for 28 days; default vs `target_cover_weeks = [0.5, 1.0]` | Facility shortfalls: 1 of 200 suppliers (default) → 24 of 200 (low stock). Customers still lose nothing within 56 days. |
| Do the results hold on other data? (note 1, 3, 9) | same pipeline on `precursor_strength = 2.0` and data seeds 7 and 123 | No model wins everywhere (table below). |

Test PR-AUC at ≤ 3 weeks (temporal models: mean of 3 seeds):

| dataset | random | LR tabular | XGBoost tabular | hgt_only | hgt_gru | gru_no_graph |
|---|---|---|---|---|---|---|
| main (seed 42) | 0.125 | 0.158 | 0.163 | **0.187** | 0.162 | 0.175 |
| stronger warning signs (`precursor_strength` 2.0) | 0.125 | 0.180 | 0.156 | **0.206** | 0.164 | 0.176 |
| data seed 7 | 0.093 | **0.182** | 0.161 | 0.135 | 0.160 | 0.179 |
| data seed 123 | 0.194 | **0.291** | 0.288 | 0.271 | 0.289 | 0.284 |

How to read it: every model beats random on every dataset, but which model is best changes with the data seed.
That is the strongest evidence for the conclusion in section 6: the differences between models on this simulator
are not reliable, and no single architecture can be called better.
