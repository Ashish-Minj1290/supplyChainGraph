"""Phase 2: raw CSVs -> one PyTorch Geometric HeteroData per weekly snapshot.

Graph for week t (snapshot_date = Sunday of week t):
  node types  supplier, factory, warehouse, distributor, customer
              x = [num_nodes, num_features] float32;  node_id = list of IDs (row i <-> node_id[i])
  edge types  supplies, ships_to, distributes_to, delivers_to   (directed, material flow)
              + rev_* copies so messages can travel upstream (customer stress -> supplier)
              alternative_supplier_for (made undirected: substitution works both ways)
              edge_attr = [num_edges, num_edge_features] float32
  labels      supplier.y = "disruption starts in t+1..t+H"; supplier.label_mask = label known

Leakage rules:
  * week-t node/edge features use only week-t rows (built by the generator from data <= t);
    delivery outcomes known only on arrival (actual lead time, on_time) are excluded
  * z-score scalers are fitted on TRAIN weeks only, then applied to every week
  * labels are never features; splits are chronological and purged (check_split)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_geometric.transforms as T
from torch_geometric.data import HeteroData

from supplygraph.validate import load

NODE_TYPES = ("supplier", "factory", "warehouse", "distributor", "customer")
STOCKED = ("factory", "warehouse", "distributor")
ID_FILE = {"supplier": "suppliers.csv", "factory": "factories.csv", "warehouse": "warehouses.csv",
           "distributor": "distributors.csv", "customer": "customers.csv"}
ALT = "alternative_supplier_for"
RELATIONS = (("supplier", "supplies", "factory"), ("factory", "ships_to", "warehouse"),
             ("warehouse", "distributes_to", "distributor"), ("distributor", "delivers_to", "customer"),
             ("supplier", ALT, "supplier"))
FLOW_EDGE_COLS = ["share", "log_promised_lead_days", "log_qty_ordered", "ship_ratio"]
ALT_EDGE_COLS = ["same_region", "shares_factory"]
SPLITS = ("train", "val", "test")
LABEL = "label_disruption_within_h"


def check_split(split: dict, n_weeks: int, horizon: int) -> dict[str, range]:
    """Validate the chronological purged split and return {name: range(weeks)}."""
    err, out = [], {}
    for name in SPLITS:
        a, b = split[f"{name}_weeks"]
        if not 0 <= a <= b:
            err.append(f"{name}_weeks must satisfy 0 <= start <= end")
        out[name] = range(a, b + 1)
    if out["test"].stop - 1 > n_weeks - 1 - horizon:
        err.append(f"test_weeks must end <= {n_weeks - 1 - horizon} (last week with a known label)")
    for early, late in zip(SPLITS, SPLITS[1:]):
        need = out[early].stop - 1 + horizon
        if out[late].start < need:
            err.append(f"{late}_weeks must start >= {need}: {early} labels look {horizon} weeks ahead")
    if err:
        raise ValueError("Invalid split:\n  " + "\n  ".join(err))
    return out


def node_features(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Unscaled numeric features per node type, indexed by (week, id), plus a region_code column."""
    snap = t["supplier_snapshots.csv"].merge(t["suppliers.csv"], on="supplier_id")
    snap["lead_time_ratio"] = snap["recent_lead_time_days"] / snap["base_lead_time_days"]
    snap["log_orders"] = np.log1p(snap["orders_received_units"])
    snap["log_capacity"] = np.log1p(snap["capacity_units_per_week"])
    sup_cols = ["financial_health_score", "capacity_load", "log_orders", "fill_rate", "recent_lead_time_days",
                "lead_time_ratio", "recent_on_time_rate", "defect_rate", "active_disruption",
                "weeks_since_last_disruption", "past_disruption_count", "log_capacity", "base_lead_time_days",
                "base_defect_rate"]
    out = {"supplier": snap.set_index(["week", "supplier_id"])[sup_cols + ["region_code"]]}

    inv = t["inventory_snapshots.csv"]
    for k in STOCKED:
        df = inv[inv["entity_type"] == k].merge(t[ID_FILE[k]], left_on="entity_id", right_on=f"{k}_id")
        for c in ("on_hand_start_units", "inbound_units", "demand_units", "shipped_units", "on_hand_end_units",
                  "days_of_cover"):
            df[f"log_{c}"] = np.log1p(df[c])
        cols = [c for c in df.columns if c.startswith("log_")] + ["fill_rate", "target_cover_weeks"]
        out[k] = df.rename(columns={"entity_id": "id"}).set_index(["week", "id"])[cols + ["region_code"]]

    d = t["deliveries.csv"]
    cust = (d[d["relation"] == "delivers_to"].groupby(["order_week", "dst_id"])[["qty_ordered", "qty_shipped"]]
            .sum().reset_index().merge(t["customers.csv"], left_on="dst_id", right_on="customer_id"))
    cust["log_demand"] = np.log1p(cust["qty_ordered"])
    cust["fill_rate"] = np.where(cust["qty_ordered"] > 0, cust["qty_shipped"] / cust["qty_ordered"], 1.0)
    cust["log_base_demand"] = np.log1p(cust["base_weekly_demand"])
    out["customer"] = (cust.rename(columns={"order_week": "week"}).set_index(["week", "customer_id"])
                       [["log_demand", "fill_rate", "log_base_demand", "demand_volatility", "region_code"]])
    return out


def edge_features(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Unscaled flow-edge features per relation, indexed by (week, edge_id). Only values known when the
    order is placed and shipped (week t); arrival outcomes are deliberately left out."""
    f = t["deliveries.csv"].merge(t["edges.csv"][["edge_id", "share", "promised_lead_time_days"]], on="edge_id")
    f["log_promised_lead_days"] = np.log1p(f["promised_lead_time_days"])
    f["log_qty_ordered"] = np.log1p(f["qty_ordered"])
    f["ship_ratio"] = np.where(f["qty_ordered"] > 0, f["qty_shipped"] / f["qty_ordered"], 1.0)
    f = f.rename(columns={"order_week": "week"}).set_index(["week", "edge_id"])
    return {r: g[FLOW_EDGE_COLS] for r, g in f.groupby("relation")}


def _zscore(df: pd.DataFrame, cols: list[str], train_weeks: range):
    train = df.loc[df.index.get_level_values("week").isin(train_weeks), cols]
    mu, sd = train.mean(), train.std(ddof=0).replace(0, 1.0)
    return (df[cols] - mu) / sd, {"columns": cols, "mean": mu.tolist(), "std": sd.tolist()}


def unscale(g: HeteroData, meta: dict, kind: str, name: str, edge: tuple | None = None) -> np.ndarray:
    """Inverse z-score of one node (or edge) feature column back to its raw (pre-scaling) value."""
    if edge is None:
        values, names, sc = g[kind].x, meta["feature_names"][kind], meta["scalers"][kind]
    else:
        values, names, sc = g[edge].edge_attr, meta["edge_feature_names"][edge[1]], meta["scalers"][f"edge:{edge[1]}"]
    j = sc["columns"].index(name)
    return values[:, names.index(name)].numpy() * sc["std"][j] + sc["mean"][j]


def build(raw_dir: str | Path, split: dict) -> tuple[list[HeteroData], dict]:
    """Return (one HeteroData per week, metadata with ids, dates, feature names, scalers and split)."""
    t, man = load(raw_dir)
    n_weeks, horizon = man["n_weeks"], man["label_horizon_weeks"]
    weeks = check_split(split, n_weeks, horizon)
    regions = man["config"]["entities"]["regions"]
    ids = {k: t[ID_FILE[k]][f"{k}_id"].tolist() for k in NODE_TYPES}
    pos = {k: pd.Series(range(len(v)), index=v) for k, v in ids.items()}
    dates = t["supplier_snapshots.csv"].groupby("week")["snapshot_date"].first()

    x, feat_names, scalers = {}, {}, {}
    for k, df in node_features(t).items():
        z, scalers[k] = _zscore(df, [c for c in df.columns if c != "region_code"], weeks["train"])
        onehot = pd.DataFrame(np.eye(len(regions))[df["region_code"]], index=df.index,
                              columns=[f"region_{r}" for r in regions])
        x[k] = z.join(onehot)
        feat_names[k] = list(x[k].columns)

    edges = t["edges.csv"]
    edge_ids, edge_index = {}, {}
    for s, r, d in RELATIONS:
        e = edges[edges["relation"] == r]
        edge_ids[r] = e["edge_id"].tolist()
        edge_index[(s, r, d)] = torch.tensor(np.stack([pos[s][e["src_id"]].to_numpy(),
                                                       pos[d][e["dst_id"]].to_numpy()]), dtype=torch.long)
    e_attr = {}
    for r, df in edge_features(t).items():
        e_attr[r], scalers[f"edge:{r}"] = _zscore(df, FLOW_EDGE_COLS, weeks["train"])
    alt = edges[edges["relation"] == ALT]
    region = t["suppliers.csv"].set_index("supplier_id")["region_code"]
    factories = edges[edges["relation"] == "supplies"].groupby("src_id")["dst_id"].agg(set)
    alt_attr = torch.tensor(np.c_[region[alt["src_id"]].to_numpy() == region[alt["dst_id"]].to_numpy(),
                                  [bool(factories[a] & factories[b]) for a, b in zip(alt["src_id"], alt["dst_id"])]],
                            dtype=torch.float32)

    labels = t["supplier_snapshots.csv"].set_index(["week", "supplier_id"])[LABEL]
    week_split = {w: name for name, rng in weeks.items() for w in rng}
    to_undirected = T.ToUndirected(reduce="mean")   # mean: symmetric alt-edge flags stay 0/1 when merged
    snapshots = []
    for w in range(n_weeks):
        g = HeteroData()
        for k in NODE_TYPES:
            g[k].x = torch.tensor(x[k].loc[w].reindex(ids[k]).to_numpy(), dtype=torch.float32)
            g[k].node_id = ids[k]
        for (s, r, d), ei in edge_index.items():
            g[s, r, d].edge_index = ei
            g[s, r, d].edge_attr = alt_attr if r == ALT else torch.tensor(
                e_attr[r].loc[w].reindex(edge_ids[r]).to_numpy(), dtype=torch.float32)
        y = labels.loc[w].reindex(ids["supplier"])
        g["supplier"].y = torch.tensor(y.fillna(0).to_numpy(), dtype=torch.float32)
        g["supplier"].label_mask = torch.tensor(y.notna().to_numpy())
        g.week, g.snapshot_date, g.split = w, dates[w], week_split.get(w, "none")
        g = to_undirected(g)
        g.validate(raise_on_error=True)
        snapshots.append(g)

    meta = {
        "seed": man["seed"], "n_weeks": n_weeks, "label_horizon_weeks": horizon,
        "split": {k: [v.start, v.stop - 1] for k, v in weeks.items()},
        "snapshot_dates": dates.tolist(), "node_ids": ids, "edge_ids": edge_ids,
        "feature_names": feat_names,
        "edge_feature_names": {r: ALT_EDGE_COLS if r == ALT else FLOW_EDGE_COLS for _, r, _ in RELATIONS},
        "scalers": scalers,
        "edge_types": [list(et) for et in snapshots[0].edge_types],
        "raw_sha256": {f: v["sha256"] for f, v in man["files"].items()},
    }
    return snapshots, meta


def validate_snapshots(snaps: list[HeteroData], meta: dict, raw_dir: str | Path) -> list[tuple[str, bool, str]]:
    """Independent checks of the built graphs against the raw CSVs. Returns (name, passed, detail)."""
    t, _ = load(raw_dir)
    res = []

    def check(name, ok, detail=""):
        res.append((name, bool(ok), detail))

    n_weeks, H = meta["n_weeks"], meta["label_horizon_weeks"]
    g0 = snaps[0]
    raw_dates = t["supplier_snapshots.csv"].groupby("week")["snapshot_date"].first().tolist()
    check("one snapshot per week in chronological order", [g.week for g in snaps] == list(range(n_weeks)),
          f"{len(snaps)} snapshots")
    check("snapshot_date matches raw data", [g.snapshot_date for g in snaps] == raw_dates,
          f"{raw_dates[0]} .. {raw_dates[-1]}")
    tag = {w: n for n, (a, b) in meta["split"].items() for w in range(a, b + 1)}
    check("split tags match configured weeks", all(g.split == tag.get(g.week, "none") for g in snaps))

    # nodes: ids, shapes, values
    inv = t["inventory_snapshots.csv"]
    probes = {"supplier": ("financial_health_score",
                           t["supplier_snapshots.csv"].set_index(["week", "supplier_id"])["financial_health_score"]),
              **{k: ("fill_rate", inv[inv["entity_type"] == k].set_index(["week", "entity_id"])["fill_rate"])
                 for k in STOCKED},
              "customer": ("log_base_demand", pd.Series(
                  np.tile(np.log1p(t["customers.csv"]["base_weekly_demand"].to_numpy()), n_weeks),
                  index=pd.MultiIndex.from_product([range(n_weeks), t["customers.csv"]["customer_id"]])))}
    for k in NODE_TYPES:
        csv_ids = t[ID_FILE[k]][f"{k}_id"].tolist()
        check(f"{k}: node_id = CSV order, unique", len(set(csv_ids)) == len(csv_ids)
              and all(g[k].node_id == csv_ids == meta["node_ids"][k] for g in snaps), f"{len(csv_ids)} nodes")
        want = (len(csv_ids), len(meta["feature_names"][k]))
        check(f"{k}: x is float32 {list(want)}, finite, every week",
              all(tuple(g[k].x.shape) == want and g[k].x.dtype == torch.float32 and torch.isfinite(g[k].x).all()
                  for g in snaps))
        name, raw = probes[k]
        err = max(np.abs(unscale(g, meta, k, name) - raw.loc[g.week].reindex(g[k].node_id).to_numpy()).max()
                  for g in snaps)
        check(f"{k}: ID->row mapping ({name} round-trips to raw CSV)", err < 1e-3, f"max error {err:.1g}")
        onehot = torch.stack([g[k].x[:, len(meta["scalers"][k]["columns"]):] for g in snaps])
        check(f"{k}: region one-hot has exactly one 1 per node", torch.all(onehot.sum(-1) == 1))

    # edges: index, attributes, reverse
    edges = t["edges.csv"]
    region = t["suppliers.csv"].set_index("supplier_id")["region_code"]
    for s, r, d in RELATIONS:
        e = edges[edges["relation"] == r]
        ei = g0[s, r, d].edge_index
        same = all(torch.equal(g[s, r, d].edge_index, ei) for g in snaps)
        in_range = ei.dtype == torch.long and ei.dim() == 2 and ei.shape[0] == 2 and bool(
            (ei >= 0).all() and (ei[0] < g0[s].num_nodes).all() and (ei[1] < g0[d].num_nodes).all())
        check(f"{r}: edge_index long [2, E], in range, same every week", same and in_range, f"E={ei.shape[1]}")
        if not in_range:   # cannot map indices to IDs; remaining edge checks would crash
            continue
        pairs = list(zip(np.array(g0[s].node_id)[ei[0]], np.array(g0[d].node_id)[ei[1]]))
        if r == ALT:
            want = set(zip(e["src_id"], e["dst_id"])) | set(zip(e["dst_id"], e["src_id"]))
            maps = set(pairs) == want and len(pairs) == len(want)
        else:
            maps = pairs == list(zip(e["src_id"], e["dst_id"]))
        check(f"{r}: edge_index maps to edges.csv rows by ID", maps)
        n_feat = len(meta["edge_feature_names"][r])
        check(f"{r}: edge_attr float32 [E, {n_feat}], finite",
              all(tuple(g[s, r, d].edge_attr.shape) == (ei.shape[1], n_feat) and torch.isfinite(g[s, r, d].edge_attr).all()
                  for g in snaps))
        if r == ALT:
            a = g0[s, r, d].edge_attr
            region_ok = np.array_equal(a[:, 0].numpy(), (region[[p[0] for p in pairs]].to_numpy()
                                                         == region[[p[1] for p in pairs]].to_numpy()).astype(np.float32))
            check(f"{r}: undirected, flags binary, same_region correct", region_ok and set(a.unique().tolist()) <= {0.0, 1.0})
        else:
            err = max(np.abs(unscale(g, meta, s, "share", (s, r, d)) - e["share"].to_numpy()).max() for g in snaps)
            check(f"{r}: edge_attr row i belongs to edge i (share round-trips)", err < 1e-3, f"max error {err:.1g}")
            rev = (d, f"rev_{r}", s)
            check(f"rev_{r}: reverse of {r} with same edge_attr", all(
                torch.equal(g[rev].edge_index, g[s, r, d].edge_index.flip(0))
                and torch.equal(g[rev].edge_attr, g[s, r, d].edge_attr) for g in snaps))

    # normalisation (train weeks only) and leakage
    train = [g for g in snaps if g.split == "train"]
    blocks = [torch.cat([g[k].x[:, :len(meta["scalers"][k]["columns"])] for g in train]) for k in NODE_TYPES]
    blocks += [torch.cat([g[s, r, d].edge_attr for g in train]) for s, r, d in RELATIONS if r != ALT]
    worst = 0.0
    for b in blocks:
        sd = b.std(0, unbiased=False)
        worst = max(worst, b.mean(0).abs().max().item(), (sd[sd > 1e-6] - 1).abs().max().item())
    check("z-scored columns: mean 0, std 1 over train weeks", worst < 1e-3, f"max deviation {worst:.1g}")
    # raw columns that are labels, simulator truth, or only known on arrival (recent_on_time_rate is
    # fine: the generator builds it from deliveries that already arrived)
    forbidden = {LABEL, "actual_lead_days", "on_time", "arrival_week", "arrival_date", "qty_received",
                 "start_week", "end_week", "duration_weeks", "severity", "cause"}
    leaky = [f for names in [*meta["feature_names"].values(), *meta["edge_feature_names"].values()]
             for f in names if f in forbidden]
    check("no label or future-only column used as a feature", not leaky, str(leaky) if leaky else "")
    y_ok = all(set(g["supplier"].y.unique().tolist()) <= {0.0, 1.0}
               and bool(g["supplier"].label_mask.all()) == (g.week <= n_weeks - 1 - H)
               and bool(g["supplier"].label_mask.any()) == (g.week <= n_weeks - 1 - H)
               and not g["supplier"].y[~g["supplier"].label_mask].any() for g in snaps)
    check(f"labels binary; masked exactly in the last {H} weeks", y_ok)
    return res


def save(snapshots: list[HeteroData], meta: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(snapshots, out / "snapshots.pt")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def load_processed(out_dir: str | Path) -> tuple[list[HeteroData], dict]:
    out = Path(out_dir)
    # weights_only=False: the file holds HeteroData objects we wrote ourselves, not untrusted weights
    return torch.load(out / "snapshots.pt", weights_only=False), json.loads((out / "metadata.json").read_text())
