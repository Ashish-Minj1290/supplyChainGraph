# Methodology

This document explains **what** each part of SupplyGraph does, **why** that method was chosen, and how
the supply chain is represented as a graph. Results are in [results.md](results.md); the data itself is
described in [dataset.md](dataset.md).

## 1. Problem formulation

* **Prediction (learned):** for each supplier *s* and week *t*, estimate
  P(a new disruption of *s* starts in weeks *t+1 .. t+h*), for h = 1, 2, 3, using only data available at
  the end of week *t*. This is binary classification with class imbalance (about 12 % positives at h = 3).
* **Impact (deterministic):** if supplier *s* loses a share of its capacity for *d* days, which downstream
  factories, warehouses, distributors and customers are affected, when they run out of stock, how much demand
  goes unmet, and how much alternative suppliers can recover.

The two answers are kept separate on purpose: the GNN says *how likely*; the simulation says *how bad*.
Neither is an input to the other.

## 2. Synthetic data generation (Phase 1)

There is no public dataset that combines a multi-tier network, weekly operations and disruption labels, so
the project generates one with a seeded, documented process (`src/supplygraph/generator.py`):

1. Build a five-tier network (200/30/40/50/200 nodes) with same-region bias and registered alternatives.
2. Simulate 8 burn-in weeks plus 52 recorded weeks. Each week: seasonal customer demand flows upstream by order
   shares; suppliers ship up to their capacity; facilities keep target stock cover; deliveries arrive after
   their lead time.
3. Supplier hazard = logistic function of hidden financial health (random walk), overload, hidden regional
   shocks and contagion from co-suppliers. Disruptions remove 30-100 % of capacity for 1-4 weeks.
4. Hidden causes leak into **observable** indicators (financial score, lead times, fill rate, defects) with a
   configurable strength, so the task is learnable but not trivial.
5. Labels are derived from the event table *after* simulation; features never read it.

Determinism: one `numpy.random.Generator` seeded from the config; all CSVs are written in a fixed order and
hashed into `manifest.json`.

## 3. Graph representation (Phase 2)

A supply chain is naturally a **heterogeneous directed graph**: different entity types with different
attributes, connected by different relation types. Each weekly snapshot is a PyTorch Geometric `HeteroData`:

* 5 node types with type-specific feature matrices (supplier 20, facilities 14, customer 10 features);
* 5 relation types plus 4 reverse relations (`rev_supplies`, ...), each with its own `edge_index` and edge
  features (order share, promised lead time, quantity, ship ratio);
* stable string ids per node (`node_id`) and an id <-> index mapping in `metadata.json`, so predictions can
  always be traced back to `SUP_0028` and not just "row 28".

**Why reverse edges:** message passing follows edge direction. Without `rev_supplies`, a supplier would never
receive information from the factories it serves (their stock levels, fill rates).

**Why snapshots rather than one temporal graph:** the structure is fixed but the state changes weekly. One
snapshot per week keeps every graph strictly "as of" its date, which makes leakage easy to reason about and
test.

**Feature engineering:** counts and quantities are log-transformed (heavy-tailed), region is one-hot encoded,
continuous features are z-scored with the mean and standard deviation of training weeks only. Lead-time and
on-time features use only deliveries that had arrived by the snapshot date.

**NetworkX analytics** (`analytics.py`) run on the static network: degree, betweenness, downstream customer
count, *demand exposure* (customer demand per week that depends on a supplier, obtained by multiplying order
shares along every path and summing), and *single points of failure* (remove a node, count customers that can
no longer be reached from any supplier). These metrics feed the "tabular + graph" baselines and the dashboard.

## 4. Chronological split and leakage control

```
weeks   0 ............ 32 | 33 34 | 35 ... 40 | 41 42 | 43 ... 48 | 49 50 51
        train               purge   validation  purge   test        label unknown
```

* The label at week *t* looks 3 weeks ahead, so a gap of H = 3 between splits (purge) ensures no training
  label window overlaps validation or test weeks. `check_split` refuses configurations that violate this.
* Scalers, class weights and `pos_weight` are computed from training rows only.
* Hyperparameters, early stopping and decision thresholds use validation only. The test split is evaluated
  once, by separate scripts (`evaluate.py`, `evaluate_temporal.py`); `train.py` never loads test labels.
* Tests prove these properties rather than assume them: corrupting every test-week feature and label leaves
  trained weights bit-identical; a prediction for week *t* does not change when later snapshots are
  corrupted (re-checked in the Phase 9 audit for every HGT seed and the main temporal model).

## 5. Baselines (Phase 3)

**Why:** a GNN result only means something next to strong simple models on the same rows.

* **Logistic Regression** (L2, class-weighted) - linear, interpretable.
* **XGBoost** (histogram trees, `scale_pos_weight`, early stopping on validation PR-AUC) - strong on tabular data.
* Two feature sets: *tabular* (the supplier's own 20 features) and *tabular + graph* (plus NetworkX metrics),
  to separate "graph information" from "graph neural network".
* Grid search on validation PR-AUC; threshold = max F1 on validation.

## 6. Heterogeneous Graph Transformer (Phase 4)

**Why HGT** (Hu et al., 2020): node and edge types carry meaning here (a factory's message to a supplier is not
the same as an alternative supplier's). HGT gives each node type its own key/query/value projections and each
relation its own attention and message matrices, and attention lets a node weigh individual neighbours
(for example the factory that buys most from it). Alternatives considered: R-GCN (relation-specific weights but
no attention), HAN (needs hand-designed meta-paths), and a homogeneous GCN (loses types).

Architecture (`src/supplygraph/hgt.py`):

```
x_type --Linear(F_type -> 32) + GELU + dropout--> h_type        (one encoder per node type)
h --HGTConv(32, 2 heads, 9 edge types, gated skip)--> h'        (1 layer selected on validation)
h'_supplier --MLP--> logit                                      (binary head)
```

* Loss: binary cross-entropy with `pos_weight` = negatives / positives in training (6.86).
* AdamW (lr 1e-3, weight decay 1e-4), dropout 0.3, gradient clipping 1.0, up to 150 epochs, early stopping on
  validation PR-AUC (patience 20), best weights restored, checkpoint saved with data hashes and versions.
* hidden in {32, 64} x layers in {1, 2} searched with seed 0; the winner retrained with seeds 0, 1, 2.
* Limitation: `HGTConv` does not take edge features; relation types carry the edge meaning.

## 7. Temporal model: HGT + GRU (Phase 5)

**Why:** disruptions may be preceded by trends (lead times creeping up, fill rate falling) that one snapshot
cannot show. A GRU is a recurrent network with fewer parameters than an LSTM, suited to short sequences
(4-8 weeks) and small data.

```
for each week k in t-W+1 .. t:      z_k = HGT_encoder(G_k)[supplier]  ||  x_k[supplier]   (shared weights)
h = GRU(z_{t-W+1}, ..., z_t)        (oldest first; final hidden state)
logits = MLP(h)  -> one logit per horizon h = 1, 2, 3   (multi-task)
```

* Encoder and GRU are trained **jointly** end to end.
* The raw supplier features are concatenated to the embedding (skip connection) so simple temporal signals are
  not lost in message passing.
* `pos_weight` per horizon from training labels; threshold per horizon from validation.
* Ablations isolate each component: no graph, no history, no raw skip, longer window, and HGT-only.
* `window(snaps, t, W)` refuses non-consecutive or out-of-range windows; `inference.py` (used by the API)
  imports no training code.

## 8. Evaluation metrics

* **PR-AUC (average precision)** is the primary metric. With about 12 % positives, ROC-AUC can look good while
  most alerts are false; PR-AUC focuses on the positive class. Random ranking scores the positive rate.
* ROC-AUC, precision, recall, F1 and the confusion matrix at the validation-chosen threshold.
* 95 % bootstrap intervals (1,000 resamples of rows) and mean ± std over 3 seeds; a paired by-seed
  difference for HGT+GRU vs HGT-only.
* Brier score is reported, but probabilities are not calibrated (class weighting shifts them upward).

## 9. Disruption simulation and inventory risk (Phase 6)

A deterministic, day-by-day flow simulation (`src/supplygraph/simulation.py`), no learning and no randomness:

1. **Demand:** customer orders of the chosen week / 7, pushed upstream through the order shares, so each node's
   normal daily demand equals what it ships when nothing is short.
2. **Flow per day:** every node orders its fixed share from each supplier; a node ships what it has (stock
   plus arrivals, or daily capacity for suppliers); if requests exceed what is available, every downstream
   partner receives the same fill fraction; shipments arrive after the edge lead time; goods already in
   transit keep arriving.
3. **Scenarios** with the same model: *normal*; *disrupted* (capacity x (1 - severity) for the duration;
   nobody reacts); *mitigated* (disrupted + spare capacity of ranked alternatives sent to affected factories
   after their lead time, plus 7 onboarding days for a registered alternative that does not yet supply the
   factory).
4. **Outputs per node:** dependency share on the supplier (product of shares along paths), exposure units per
   week, stock on hand, daily consumption, static days of cover (stock / daily demand), estimated days to
   stock-out (stock / lost daily supply), simulated stock-out day and unmet units in each scenario; plus
   customer service level.
5. **Lost supply** for a partial disruption accounts for spare capacity:
   `(min(d, c) - min(d, c(1 - severity))) / d` for demand *d* and capacity *c*.
6. **Alternative ranking:** score = 0.40 x coverage of the lost volume + 0.25 x compatibility (1.0 registered
   alternative, 0.7 existing supplier of the factory) + 0.20 x lead time + 0.15 x cost, each scaled to [0, 1];
   spare capacity is allocated greedily by score. The data has no prices, so cost is an **assumed** relative
   index (cross-region premium + holding cost over the lead time + defect rate), labelled as such everywhere.

The engine reports its 9 assumptions with every result (API, CLI and dashboard).

## 10. System (Phases 7-8)

FastAPI loads the data, graph snapshots, analytics and the trained checkpoint **once at start-up** (verifying
the data hash recorded in the checkpoint) and never trains. GNN risk per week is computed on first request and
cached. Simulation runs are stored in PostgreSQL (SQLite fallback). The React dashboard calls only these
endpoints; every panel is labelled as GNN prediction, deterministic simulation, observed data, network analytics
or offline evaluation. See [architecture.md](architecture.md) and [api.md](api.md).
