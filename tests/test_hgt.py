"""Phase 4 tests: HGT shapes, typed message passing, leakage guards, reproducibility, early stopping, checkpoints."""
import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score

from supplygraph.analytics import node_metrics
from supplygraph.baseline import dataset
from supplygraph.graph import build
from supplygraph.hgt import (build_model, load_checkpoint, pos_weight, predict_split, save_checkpoint, set_seed,
                             split_snaps, train_hgt)

ARCH = {"hidden": 16, "heads": 2, "layers": 2, "dropout": 0.1}
OPT = {"lr": 0.005, "weight_decay": 0.0, "max_epochs": 4, "patience": 2}


@pytest.fixture(scope="module")
def graph(small_cfg, small_raw):
    return build(small_raw, small_cfg["split"])


@pytest.fixture(scope="module")
def trained(graph):
    snaps, _ = graph
    return train_hgt(snaps, ARCH, OPT, seed=0)


def _logits(model, g):
    model.eval()
    with torch.no_grad():
        return model(g.x_dict, g.edge_index_dict)


def test_shapes(graph):
    snaps, _ = graph
    set_seed(0)
    model = build_model(snaps[0], ARCH)
    g = snaps[0]
    assert model.embed(g.x_dict, g.edge_index_dict).shape == (g["supplier"].num_nodes, ARCH["hidden"])
    assert _logits(model, g).shape == (g["supplier"].num_nodes,)


def test_messages_follow_typed_edges(graph):
    """1 layer: perturbing factory j changes exactly the suppliers that supply j."""
    snaps, _ = graph
    set_seed(0)
    model = build_model(snaps[0], {**ARCH, "layers": 1})
    g = snaps[0].clone()
    base = _logits(model, g)
    j = 0
    g["factory"].x[j] += 5.0
    changed = set(torch.nonzero((_logits(model, g) - base).abs() > 1e-6).flatten().tolist())
    ei = g["supplier", "supplies", "factory"].edge_index
    suppliers_of_j = set(ei[0, ei[1] == j].tolist())
    assert changed == suppliers_of_j and changed


def test_receptive_field_is_two_hops(graph):
    """2 layers cannot reach customers (supplier -> factory -> warehouse -> distributor -> customer)."""
    snaps, _ = graph
    set_seed(0)
    model = build_model(snaps[0], ARCH)
    g = snaps[0].clone()
    base = _logits(model, g)
    g["customer"].x += 5.0
    assert torch.allclose(_logits(model, g), base)
    g["warehouse"].x += 5.0   # 2 hops away: must matter
    assert not torch.allclose(_logits(model, g), base)


def test_pos_weight_uses_training_labels_only(graph):
    snaps, _ = graph
    y = torch.cat([g["supplier"].y[g["supplier"].label_mask] for g in split_snaps(snaps, "train")])
    assert pos_weight(split_snaps(snaps, "train")) == pytest.approx(float((y == 0).sum() / (y == 1).sum()))


def test_training_ignores_test_period_and_is_reproducible(graph, trained):
    snaps, _ = graph
    corrupted = [g.clone() for g in snaps]
    for g in corrupted:
        if g.split == "test":
            for k in g.node_types:
                g[k].x[:] = 99.0
            g["supplier"].y = 1 - g["supplier"].y
    model2, hist2, _ = train_hgt(corrupted, ARCH, OPT, seed=0)
    model1, hist1, _ = trained
    assert hist1 == hist2
    assert all(torch.equal(v, model2.state_dict()[k]) for k, v in model1.state_dict().items())


def test_early_stopping_restores_best_epoch(graph, trained):
    snaps, _ = graph
    model, history, info = trained
    assert len(history) <= OPT["max_epochs"]
    best = max(history, key=lambda h: h["val_pr_auc"])
    assert info["best_epoch"] == best["epoch"] and info["val_pr_auc"] == pytest.approx(best["val_pr_auc"])
    y, p, _ = predict_split(model, snaps, "val")
    assert average_precision_score(y, p) == pytest.approx(info["val_pr_auc"])


def test_loss_decreases(graph):
    snaps, _ = graph
    _, history, _ = train_hgt(snaps, ARCH, {**OPT, "max_epochs": 8, "patience": 100}, seed=1)
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_checkpoint_roundtrip(graph, trained, tmp_path):
    snaps, _ = graph
    model, _, info = trained
    with pytest.raises(Exception):   # non-plain objects must be rejected at save time
        save_checkpoint(tmp_path / "bad.pt", model, snaps[0], ARCH, {"versions": {"torch": torch.__version__}})
    save_checkpoint(tmp_path / "model.pt", model, snaps[0], ARCH,
                    {"info": info, "threshold": 0.5, "versions": {"torch": str(torch.__version__)}})
    loaded, ckpt = load_checkpoint(tmp_path / "model.pt")
    assert ckpt["threshold"] == 0.5 and ckpt["arch"] == ARCH
    assert np.array_equal(predict_split(model, snaps, "test")[1], predict_split(loaded, snaps, "test")[1])


def test_same_test_rows_as_baselines(graph, small_data, trained):
    snaps, meta = graph
    an = node_metrics(small_data["edges.csv"], small_data["customers.csv"])
    _, y_b, keys_b, *_ = dataset(snaps, meta, an, "tabular", "test")
    y_h, _, keys_h = predict_split(trained[0], snaps, "test")
    assert keys_h == keys_b and np.array_equal(y_h, y_b)
