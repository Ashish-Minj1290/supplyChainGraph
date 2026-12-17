# Demonstration scenario (about 10 minutes)

A scripted walkthrough for the project demonstration and viva. Every number below was observed on the
seed-42 dataset with the shipped checkpoints; if you regenerate or retrain, the numbers change but the steps
do not.

## Before the demo

```
docker compose up -d db
DATABASE_URL=postgresql+psycopg://supplygraph:supplygraph-dev@localhost:5432/supplygraph \
  uv run uvicorn supplygraph.api.app:app --port 8000
cd frontend && npm run dev
```

Open http://localhost:5173 and leave the header week on **W51 · 2026-01-04**. Open the Supplier risk tab once
before the audience arrives (the first scoring of a week takes a few seconds; afterwards it is cached).
Optional proof that the system works end to end: `uv run python scripts/e2e_check.py` (28/28 checks).

## Story

> "A manufacturer wants to know which suppliers may fail soon, and what happens downstream if a critical one
> does. The GNN answers the first question as a ranking; a deterministic simulation answers the second.
> Everything runs on synthetic data, so the point is the method, not the numbers."

### 1. Overview tab (1 min) - the network at a glance
![Overview](screenshots/01_overview.png)
* 520 nodes: 200 suppliers, 30 factories, 40 warehouses, 50 distributors, 200 customers; 52 weekly snapshots.
* 26 suppliers are flagged by the GNN at the 3-week horizon (risk above the validation threshold).
* 15 facilities are on watch (≤ 14 days of stock cover), none critical.
* 62 single points of failure and 68 suppliers without a registered alternative (network analytics).
* Point out the badges: **GNN prediction**, **network analytics**, **observed data**. Every panel says
  where its numbers come from.

### 2. Network tab (2 min) - heterogeneous graph and downstream reach
![Network](screenshots/02_network_downstream.png)
* Five node types in columns, coloured by type; suppliers shaded by GNN risk rank.
* Click **SUP_0028**: its downstream path lights up (80 nodes) and the side panel shows its attributes, demand
  exposure 987 units/week reaching 63 customers, and GNN rank #58 of 200.
* Explain: this is the same typed graph the HGT sees, one snapshot per week, with reverse edges for upstream
  messages.

### 3. Supplier risk tab (2 min) - what the GNN predicts
![Risk](screenshots/03_supplier_risk.png)
* Ranking at week 51: SUP_0090 first (P(start ≤ 3 weeks) = 0.597).
* Show the trend chart and the observed-signals table (only inputs available at the time; no labels).
* Say clearly: probabilities are uncalibrated and squeezed around 0.5-0.6; use the **rank**. On the test weeks
  the model is about 1.3-1.5x better than random ranking, which is weak (see step 6).

### 3b. GNN live tab (2 min) - inside the model

- Pick SUP_0090 (rank 1 in week 51). The five stages light up in order: input features, per-type encoder,
  HGT message passing, GRU memory over weeks 48-51, risk head. Hover any cell to read its value.
- Press **Play weeks 40-51**: the real model is re-run week by week; cells, probabilities and the orange dot on
  the trend chart move together.
- Point at "What the neighbours contribute": removing either factory's messages changes the probability by
  about 0.0002. Say it plainly: the trained model relies on the supplier's own signals, which is why the GNNs
  did not clearly beat the baselines.
- Tip: the **Guided tour** button in the header walks through every tab and highlights each panel.

### 4. Inventory tab (1 min) - observed exposure
![Inventory](screenshots/04_inventory.png)
* Lowest days of cover: FAC_0018 at 8.0 days (watch). Click a bar for its 52-week history.

### 5. Simulation tab (3 min) - what if SUP_0028 fails?
![Simulation](screenshots/05_simulation.png)
Choose SUP_0028, capacity lost 100 %, duration **56** days, horizon **84** days, Run simulation
(or open the stored run). Observed results:

| | normal | disrupted | with alternatives |
|---|---|---|---|
| facility orders unserved | 0 | **1,464.7 units** | 92.9 units |
| first stock-out | none | **FAC_0027 on day 60** | day 69 |
| customer demand unmet | 0 | 0 | 0 |

* FAC_0027 buys 36 % of its supply from SUP_0028. The simple estimate (stock ÷ lost daily supply) says 46.5
  days; the simulation says day 60 because goods already in transit keep arriving.
* Alternatives recover 94 % of the shortfall; the table shows each candidate's spare capacity, lead time,
  assumed cost index and score.
* Customers are protected inside 84 days by downstream stock (about 21-29 days of cover).
* Point at the dashed box at the bottom: the GNN's probability for SUP_0028 (0.541, rank 58) is shown
  **separately** and is not an input to the simulation.
* Optional: rerun with capacity lost 40 % to show a partial disruption (only 30 % of its supply is lost because
  it has spare capacity).

### 6. Model evaluation tab (1 min) - honest results
![Evaluation](screenshots/06_model_evaluation.png)
* Same 1,200 test rows for every model; the dashed line is random ranking (0.125).
* Baselines 0.158-0.175 PR-AUC, HGT 0.173 ± 0.018, HGT-only 0.187 ± 0.011, HGT+GRU 0.162 ± 0.012.
* Conclusion stated by the page itself: HGT+GRU was worse than HGT-only in every seed; differences are inside the
  confidence intervals; this is synthetic data.

## Likely questions during the demo
* *Why does the served model not match the best test score?* It was fixed before testing; choosing it after would
  be test-set selection ([results.md](results.md)).
* *What if the API is down?* Stop uvicorn and reload: every panel shows "Cannot reach the API" with Retry.
* *What does the phone layout look like?* ![Mobile](screenshots/07_mobile_overview.png)
