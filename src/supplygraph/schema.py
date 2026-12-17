"""Data dictionary for the raw synthetic CSVs.

`role` tells later phases how a column may be used:
  id / timestamp  - keys, never model inputs
  attribute       - static entity property (usable as a node feature)
  feature         - time-varying value observable at the snapshot's week t
  label           - prediction target (future information, never an input)
  ground_truth    - simulator truth, used only to derive labels and to evaluate
  record          - transactional data; only usable for week t if arrival_week <= t
"""

_REGION = [
    ("region", "str", "attribute", "Region name"),
    ("region_code", "int", "attribute", "Integer code of region (index into config regions)"),
]
_COVER = [("target_cover_weeks", "float", "attribute", "Inventory policy: weeks of demand held as safety stock")]

_TABLES = {
    "suppliers.csv": [
        ("supplier_id", "str", "id", "Stable ID SUP_####"),
        *_REGION,
        ("capacity_units_per_week", "float", "attribute", "Nominal weekly production capacity (units)"),
        ("base_lead_time_days", "float", "attribute", "Normal lead time to factories when unstressed (days)"),
        ("base_defect_rate", "float", "attribute", "Normal fraction of defective units"),
    ],
    "factories.csv": [("factory_id", "str", "id", "Stable ID FAC_####"), *_REGION, *_COVER],
    "warehouses.csv": [("warehouse_id", "str", "id", "Stable ID WH_####"), *_REGION, *_COVER],
    "distributors.csv": [("distributor_id", "str", "id", "Stable ID DIS_####"), *_REGION, *_COVER],
    "customers.csv": [
        ("customer_id", "str", "id", "Stable ID CUS_####"),
        *_REGION,
        ("base_weekly_demand", "float", "attribute", "Mean weekly demand before seasonality and noise (units)"),
        ("demand_volatility", "float", "attribute", "Std of log-normal weekly demand noise"),
    ],
    "edges.csv": [
        ("edge_id", "str", "id", "Stable ID EDG_#####"),
        ("src_id", "str", "id", "Source entity ID"),
        ("src_type", "str", "attribute", "supplier|factory|warehouse|distributor"),
        ("relation", "str", "attribute", "supplies|ships_to|distributes_to|delivers_to|alternative_supplier_for"),
        ("dst_id", "str", "id", "Destination entity ID"),
        ("dst_type", "str", "attribute", "factory|warehouse|distributor|customer|supplier"),
        ("share", "float", "attribute", "Fraction of the destination's orders sent over this edge (sums to 1 per destination and relation); empty for alternative_supplier_for"),
        ("base_lead_time_days", "float", "attribute", "Normal transit lead time (days); empty for alternative_supplier_for"),
        ("promised_lead_time_days", "float", "attribute", "Contractual lead time = base x 1.4 (days); empty for alternative_supplier_for"),
    ],
    "supplier_snapshots.csv": [
        ("week", "int", "timestamp", "Snapshot index t (0-based, weekly)"),
        ("snapshot_date", "date", "timestamp", "ISO date YYYY-MM-DD of the end (Sunday) of week t; all features are known by this date"),
        ("supplier_id", "str", "id", "Supplier ID"),
        ("financial_health_score", "float", "feature", "Noisy observed financial health in [0,1] (1 = healthy)"),
        ("capacity_load", "float", "feature", "Orders received in week t / nominal capacity (can exceed 1)"),
        ("orders_received_units", "float", "feature", "Units ordered by factories in week t"),
        ("fill_rate", "float", "feature", "Units shipped / units ordered in week t, in [0,1]"),
        ("recent_lead_time_days", "float", "feature", "Mean actual lead time of deliveries that ARRIVED in weeks t-3..t (base lead if none)"),
        ("recent_on_time_rate", "float", "feature", "Share of deliveries arriving in weeks t-3..t that met the promised lead time (1 if none)"),
        ("defect_rate", "float", "feature", "Observed defect fraction in week t"),
        ("active_disruption", "int", "feature", "1 if the supplier is disrupted in week t (observable at t)"),
        ("weeks_since_last_disruption", "int", "feature", "Weeks since the supplier was last disrupted (0 if now, capped at 52)"),
        ("past_disruption_count", "int", "feature", "Disruptions started up to and including week t (includes burn-in history)"),
        ("label_disruption_within_h", "int", "label", "1 if a NEW disruption starts in weeks t+1..t+H (H in manifest.json); empty for the last H weeks"),
    ],
    "inventory_snapshots.csv": [
        ("week", "int", "timestamp", "Snapshot index t"),
        ("snapshot_date", "date", "timestamp", "ISO date of the end of week t"),
        ("entity_id", "str", "id", "Factory, warehouse or distributor ID"),
        ("entity_type", "str", "attribute", "factory|warehouse|distributor"),
        ("on_hand_start_units", "float", "feature", "Inventory at the start of week t"),
        ("inbound_units", "float", "feature", "Units received in week t"),
        ("demand_units", "float", "feature", "Units ordered by downstream partners in week t"),
        ("shipped_units", "float", "feature", "Units shipped downstream in week t (<= demand)"),
        ("on_hand_end_units", "float", "feature", "start + inbound - shipped"),
        ("fill_rate", "float", "feature", "shipped / demand (1 if no demand)"),
        ("avg_daily_demand_units", "float", "feature", "Exponential moving average (alpha=0.3) of weekly demand up to t, divided by 7"),
        ("days_of_cover", "float", "feature", "on_hand_end / avg_daily_demand: days until stockout at current demand with no inbound"),
    ],
    "deliveries.csv": [
        ("delivery_id", "str", "id", "Stable ID DLV_<order_week>_<edge index>"),
        ("edge_id", "str", "id", "Edge the shipment travelled on"),
        ("relation", "str", "attribute", "Edge relation"),
        ("src_id", "str", "id", "Shipper ID"),
        ("dst_id", "str", "id", "Receiver ID"),
        ("order_week", "int", "timestamp", "Week the order was placed and shipped"),
        ("order_date", "date", "timestamp", "ISO date (Monday) of order_week"),
        ("qty_ordered", "float", "record", "Units ordered"),
        ("qty_shipped", "float", "record", "Units shipped (< ordered when the shipper is short)"),
        ("promised_lead_days", "float", "record", "Contractual lead time (days)"),
        ("actual_lead_days", "float", "record", "Actual transit time (days) - known only at arrival"),
        ("arrival_week", "int", "timestamp", "Week the shipment arrives (may be beyond the last snapshot)"),
        ("arrival_date", "date", "timestamp", "ISO arrival date"),
        ("on_time", "int", "record", "1 if actual_lead_days <= promised_lead_days - known only at arrival"),
    ],
    "disruption_events.csv": [
        ("event_id", "str", "id", "Stable ID EVT_#####"),
        ("supplier_id", "str", "id", "Disrupted supplier"),
        ("start_week", "int", "ground_truth", "First disrupted week (negative = started during burn-in)"),
        ("end_week", "int", "ground_truth", "Last disrupted week (may exceed the last snapshot)"),
        ("start_date", "date", "ground_truth", "ISO date of the start week's Monday"),
        ("end_date", "date", "ground_truth", "ISO date of the end week's Sunday"),
        ("duration_weeks", "int", "ground_truth", "end_week - start_week + 1"),
        ("severity", "float", "ground_truth", "Fraction of capacity lost while disrupted"),
        ("cause", "str", "ground_truth", "Largest hazard component at the start (financial|utilization|regional_shock|contagion) or scheduled"),
    ],
}

DATA_DICTIONARY = [
    {"file": f, "column": c, "dtype": d, "role": r, "description": desc}
    for f, cols in _TABLES.items()
    for c, d, r, desc in cols
]


def columns(file: str) -> list[str]:
    return [c for c, *_ in _TABLES[file]]


FILES = list(_TABLES)
