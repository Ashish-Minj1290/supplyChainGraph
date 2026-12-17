# Dataset documentation

The dataset is **synthetic**. It is produced by `src/supplygraph/generator.py` from `configs/default.toml`
and a random seed (default 42). It is not a real supply chain and no real company data is used.
The same seed and config produce byte-identical files (checked in Phase 9: 10/10 files identical after
regeneration).

```
uv run python scripts/generate_data.py            # -> data/raw/  (seed from config)
uv run python scripts/generate_data.py --seed 7 --out data/raw_seed7
uv run python scripts/validate_data.py            # 34 integrity checks, exit code 1 on failure
uv run python scripts/explore_data.py             # reports/eda_summary.json + figures
```

`data/` is git-ignored because it can always be regenerated.

## 1. Entities and network

| entity | count | prefix | role |
|---|---|---|---|
| Supplier | 200 | `SUP_` | makes components; has capacity, lead time, defect rate, financial health |
| Factory | 30 | `FAC_` | buys from 5-9 suppliers, holds stock, ships to warehouses |
| Warehouse | 40 | `WH_` | buys from 1-2 factories |
| Distributor | 50 | `DIS_` | buys from 1-2 warehouses |
| Customer | 200 | `CUS_` | orders from 1-2 distributors; source of demand |

Partners are chosen with a same-region bias (3x more likely). Six regions: North, South, East, West,
Central, Overseas. Each supplier has a 60 % chance of 1-2 registered alternative suppliers.

| relation | direction | edges |
|---|---|---|
| `supplies` | Supplier -> Factory | 280 |
| `ships_to` | Factory -> Warehouse | 59 |
| `distributes_to` | Warehouse -> Distributor | 83 |
| `delivers_to` | Distributor -> Customer | 297 |
| `alternative_supplier_for` | Supplier -> Supplier | 199 |
| **total** | | **918** |

The network structure is fixed over the 52 weeks; flows, stock and supplier state change every week.

## 2. Time

* 52 recorded weeks (week 0 starts 2025-01-06). Each **snapshot is dated the Sunday that ends the week**
  (2025-01-12 .. 2026-01-04).
* 8 burn-in weeks are simulated before week 0 and discarded so the data starts in a steady state.
* Demand is seasonal: suppliers run close to capacity in winter weeks (about weeks 0-12 and 44-51).

## 3. Files

| file | rows | grain |
|---|---|---|
| `suppliers.csv` | 200 | one row per supplier (static attributes) |
| `factories.csv` | 30 | static |
| `warehouses.csv` | 40 | static |
| `distributors.csv` | 50 | static |
| `customers.csv` | 200 | static |
| `edges.csv` | 918 | one row per relationship, stable `EDG_xxxxx` id |
| `supplier_snapshots.csv` | 10,400 | supplier x week (200 x 52): observed state + label |
| `inventory_snapshots.csv` | 6,240 | facility x week (120 x 52): stock, demand, days of cover |
| `deliveries.csv` | 37,388 | one row per edge x order week: ordered, shipped, lead times |
| `disruption_events.csv` | 444 | one row per disruption (ground truth; never a model input) |
| `data_dictionary.csv` | | every column with type, role and description |
| `manifest.json` | | seed, config, row counts and SHA-256 of every file |

## 4. Disruptions and the label

Each week a healthy supplier **starts** a disruption with probability `sigmoid(logit)`:

```
logit = -4.8 + 2.5 x (1 - financial_health)                      # hidden random walk
             + 3.0 x max(0, capacity_load - 0.85)                # overload
             + 2.0 x [supplier's region is in a shock]            # hidden regional shocks
             + 1.5 x (share of co-suppliers disrupted last week)  # contagion
```

A disruption lasts 1-4 weeks and removes 30-100 % of capacity. Financial health and regional shocks are
**hidden**; only noisy indicators leak into the observed features (`precursor_strength = 1.0`). This makes the
prediction task deliberately hard. One disruption is scheduled for demos (SUP_0007, week 12, 3 weeks, 90 %).

Events in the 52 recorded weeks: 424 (444 including burn-in), by main cause: financial 197, regional shock
166, utilisation 51, contagion 9, scheduled 1. 167 of 200 suppliers are disrupted at least once;
10.3 % of supplier-weeks are disrupted.

**Label** `label_disruption_within_h` for supplier *s* at week *t*:

> 1 if a **new** disruption of *s* starts in weeks *t+1 .. t+3*, else 0.
> Missing (NA) for weeks 49-51, where the 3-week window runs past the data.

9,800 supplier-weeks have a known label; 11.84 % are positive. The label is computed from the event table
only, never from features, and the features at week *t* use only information dated *t* or earlier
(lead-time and on-time features count only deliveries that had **arrived** by week *t*).

Column roles in the data dictionary:

| role | meaning | used as model input? |
|---|---|---|
| `id`, `timestamp` | keys | no (kept for joins and tracing) |
| `attribute` | static property known in advance | some (scaled, e.g. capacity, region) |
| `feature` | weekly observation known at the end of the week | yes |
| `record` | raw transaction fields (deliveries) | only through aggregated features |
| `ground_truth` | hidden truth of the simulator (event table) | **never** |
| `label` | prediction target | **never** (target only) |

The Phase 9 audit (`scripts/audit.py`) checks that no `label` or `ground_truth` column appears among the
node and edge feature names.

## 5. Graph representation (PyTorch Geometric `HeteroData`)

`scripts/build_graph.py` turns each week into one `HeteroData` object (52 snapshots in
`data/processed/snapshots.pt`; ids, feature names and scalers in `metadata.json`).

| node type | x shape | features |
|---|---|---|
| supplier | [200, 20] | financial_health_score, capacity_load, log_orders, fill_rate, recent_lead_time_days, lead_time_ratio, recent_on_time_rate, defect_rate, active_disruption, weeks_since_last_disruption, past_disruption_count, log_capacity, base_lead_time_days, base_defect_rate, 6 region one-hots |
| factory / warehouse / distributor | [30 / 40 / 50, 14] | log stock at start and end, log inbound, log demand, log shipped, log days of cover, fill rate, target cover weeks, 6 region one-hots |
| customer | [200, 10] | log demand, fill rate, log base demand, demand volatility, 6 region one-hots |

| edge type | edge_index | edge_attr |
|---|---|---|
| supplier -supplies-> factory | [2, 280] | share, log promised lead days, log qty ordered, ship ratio |
| factory -ships_to-> warehouse | [2, 59] | same 4 |
| warehouse -distributes_to-> distributor | [2, 83] | same 4 |
| distributor -delivers_to-> customer | [2, 297] | same 4 |
| supplier -alternative_supplier_for- supplier | [2, 390] | same_region, shares_factory (made undirected: substitution works both ways) |
| 4 reverse edges `rev_*` | same sizes as forward | same as forward |

Reverse edges let information flow upstream (for example a factory's stock-out reaching its suppliers).
Each snapshot also stores `node_id` (stable string ids), `week`, `snapshot_date`, `split`, and for suppliers
`y` (label) and `label_mask` (label known). Continuous features are z-scored with the mean and standard
deviation of the **training weeks only** (the audit recomputes this; maximum deviation 1.9e-6 standard
deviations). The Phase 2 validator (50 checks) covers tensor shapes, edge index bounds, id-to-index
mappings, normalisation and agreement with the raw CSVs.

## 6. Data dictionary (all columns)

Generated from `src/supplygraph/schema.py` (also written to `data/raw/data_dictionary.csv`).

### `suppliers.csv`

| column | type | role | description |
|---|---|---|---|
| `supplier_id` | str | id | Stable ID SUP_#### |
| `region` | str | attribute | Region name |
| `region_code` | int | attribute | Integer code of region (index into config regions) |
| `capacity_units_per_week` | float | attribute | Nominal weekly production capacity (units) |
| `base_lead_time_days` | float | attribute | Normal lead time to factories when unstressed (days) |
| `base_defect_rate` | float | attribute | Normal fraction of defective units |

### `factories.csv`

| column | type | role | description |
|---|---|---|---|
| `factory_id` | str | id | Stable ID FAC_#### |
| `region` | str | attribute | Region name |
| `region_code` | int | attribute | Integer code of region (index into config regions) |
| `target_cover_weeks` | float | attribute | Inventory policy: weeks of demand held as safety stock |

### `warehouses.csv`

| column | type | role | description |
|---|---|---|---|
| `warehouse_id` | str | id | Stable ID WH_#### |
| `region` | str | attribute | Region name |
| `region_code` | int | attribute | Integer code of region (index into config regions) |
| `target_cover_weeks` | float | attribute | Inventory policy: weeks of demand held as safety stock |

### `distributors.csv`

| column | type | role | description |
|---|---|---|---|
| `distributor_id` | str | id | Stable ID DIS_#### |
| `region` | str | attribute | Region name |
| `region_code` | int | attribute | Integer code of region (index into config regions) |
| `target_cover_weeks` | float | attribute | Inventory policy: weeks of demand held as safety stock |

### `customers.csv`

| column | type | role | description |
|---|---|---|---|
| `customer_id` | str | id | Stable ID CUS_#### |
| `region` | str | attribute | Region name |
| `region_code` | int | attribute | Integer code of region (index into config regions) |
| `base_weekly_demand` | float | attribute | Mean weekly demand before seasonality and noise (units) |
| `demand_volatility` | float | attribute | Std of log-normal weekly demand noise |

### `edges.csv`

| column | type | role | description |
|---|---|---|---|
| `edge_id` | str | id | Stable ID EDG_##### |
| `src_id` | str | id | Source entity ID |
| `src_type` | str | attribute | supplier/factory/warehouse/distributor |
| `relation` | str | attribute | supplies/ships_to/distributes_to/delivers_to/alternative_supplier_for |
| `dst_id` | str | id | Destination entity ID |
| `dst_type` | str | attribute | factory/warehouse/distributor/customer/supplier |
| `share` | float | attribute | Fraction of the destination's orders sent over this edge (sums to 1 per destination and relation); empty for alternative_supplier_for |
| `base_lead_time_days` | float | attribute | Normal transit lead time (days); empty for alternative_supplier_for |
| `promised_lead_time_days` | float | attribute | Contractual lead time = base x 1.4 (days); empty for alternative_supplier_for |

### `supplier_snapshots.csv`

| column | type | role | description |
|---|---|---|---|
| `week` | int | timestamp | Snapshot index t (0-based, weekly) |
| `snapshot_date` | date | timestamp | ISO date YYYY-MM-DD of the end (Sunday) of week t; all features are known by this date |
| `supplier_id` | str | id | Supplier ID |
| `financial_health_score` | float | feature | Noisy observed financial health in [0,1] (1 = healthy) |
| `capacity_load` | float | feature | Orders received in week t / nominal capacity (can exceed 1) |
| `orders_received_units` | float | feature | Units ordered by factories in week t |
| `fill_rate` | float | feature | Units shipped / units ordered in week t, in [0,1] |
| `recent_lead_time_days` | float | feature | Mean actual lead time of deliveries that ARRIVED in weeks t-3..t (base lead if none) |
| `recent_on_time_rate` | float | feature | Share of deliveries arriving in weeks t-3..t that met the promised lead time (1 if none) |
| `defect_rate` | float | feature | Observed defect fraction in week t |
| `active_disruption` | int | feature | 1 if the supplier is disrupted in week t (observable at t) |
| `weeks_since_last_disruption` | int | feature | Weeks since the supplier was last disrupted (0 if now, capped at 52) |
| `past_disruption_count` | int | feature | Disruptions started up to and including week t (includes burn-in history) |
| `label_disruption_within_h` | int | label | 1 if a NEW disruption starts in weeks t+1..t+H (H in manifest.json); empty for the last H weeks |

### `inventory_snapshots.csv`

| column | type | role | description |
|---|---|---|---|
| `week` | int | timestamp | Snapshot index t |
| `snapshot_date` | date | timestamp | ISO date of the end of week t |
| `entity_id` | str | id | Factory, warehouse or distributor ID |
| `entity_type` | str | attribute | factory/warehouse/distributor |
| `on_hand_start_units` | float | feature | Inventory at the start of week t |
| `inbound_units` | float | feature | Units received in week t |
| `demand_units` | float | feature | Units ordered by downstream partners in week t |
| `shipped_units` | float | feature | Units shipped downstream in week t (<= demand) |
| `on_hand_end_units` | float | feature | start + inbound - shipped |
| `fill_rate` | float | feature | shipped / demand (1 if no demand) |
| `avg_daily_demand_units` | float | feature | Exponential moving average (alpha=0.3) of weekly demand up to t, divided by 7 |
| `days_of_cover` | float | feature | on_hand_end / avg_daily_demand: days until stockout at current demand with no inbound |

### `deliveries.csv`

| column | type | role | description |
|---|---|---|---|
| `delivery_id` | str | id | Stable ID DLV_<order_week>_<edge index> |
| `edge_id` | str | id | Edge the shipment travelled on |
| `relation` | str | attribute | Edge relation |
| `src_id` | str | id | Shipper ID |
| `dst_id` | str | id | Receiver ID |
| `order_week` | int | timestamp | Week the order was placed and shipped |
| `order_date` | date | timestamp | ISO date (Monday) of order_week |
| `qty_ordered` | float | record | Units ordered |
| `qty_shipped` | float | record | Units shipped (< ordered when the shipper is short) |
| `promised_lead_days` | float | record | Contractual lead time (days) |
| `actual_lead_days` | float | record | Actual transit time (days) - known only at arrival |
| `arrival_week` | int | timestamp | Week the shipment arrives (may be beyond the last snapshot) |
| `arrival_date` | date | timestamp | ISO arrival date |
| `on_time` | int | record | 1 if actual_lead_days <= promised_lead_days - known only at arrival |

### `disruption_events.csv`

| column | type | role | description |
|---|---|---|---|
| `event_id` | str | id | Stable ID EVT_##### |
| `supplier_id` | str | id | Disrupted supplier |
| `start_week` | int | ground_truth | First disrupted week (negative = started during burn-in) |
| `end_week` | int | ground_truth | Last disrupted week (may exceed the last snapshot) |
| `start_date` | date | ground_truth | ISO date of the start week's Monday |
| `end_date` | date | ground_truth | ISO date of the end week's Sunday |
| `duration_weeks` | int | ground_truth | end_week - start_week + 1 |
| `severity` | float | ground_truth | Fraction of capacity lost while disrupted |
| `cause` | str | ground_truth | Largest hazard component at the start (financial/utilization/regional_shock/contagion) or scheduled |

