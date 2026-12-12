"""Audit the serialized graph dataset: counts, schema, finiteness, serialization, memory footprint.

    python scripts/verify_graphs.py            # exits non-zero on any hard failure
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import yosys_to_pyg as Y  # noqa: E402
from graph_dataset import GRAPH_ROOT, make_loaders  # noqa: E402

EXPECTED = {"train": 4003, "val": 500, "test": 501}


def nbytes(g):
    return sum(v.numel() * v.element_size() for v in g.to_dict().values() if torch.is_tensor(v))


def main():
    fails, warns, rep = [], [], {}
    all_ids = {}
    import pandas as pd
    br = pd.read_csv(os.path.join(GRAPH_ROOT, "build_report.csv"))
    for split, csv_n in EXPECTED.items():
        n_csv = len(pd.read_csv(os.path.join(ROOT, "data", "processed", f"{split}.csv")))
        if n_csv != csv_n:
            fails.append(f"{split}.csv has {n_csv} rows, expected {csv_n}")
    unparsable = br[br.error.notna()]
    if len(unparsable):
        warns.append(f"{len(unparsable)} designs could not be elaborated by Yosys: {sorted(set(unparsable.design_id))}")
    for split, csv_n in EXPECTED.items():
        want = csv_n - int((unparsable.split == split).sum())
        d = os.path.join(GRAPH_ROOT, split)
        files = sorted(f for f in os.listdir(d) if f.endswith(".pt")) if os.path.isdir(d) else []
        t0 = time.time()
        gs = [torch.load(os.path.join(d, f), weights_only=False) for f in files]
        load_s = time.time() - t0
        if len(gs) != want:
            fails.append(f"{split}: {len(gs)} graphs, expected {want}")
        n = np.array([g.num_nodes for g in gs])
        e = np.array([g.edge_index.shape[1] for g in gs])
        y = np.array([float(g.y) for g in gs])
        bad = []
        for f, g in zip(files, gs):
            ok = (g.x.shape[1] == Y.NODE_DIM and g.edge_attr.shape[1] == Y.EDGE_DIM and g.num_nodes > 0
                  and torch.isfinite(g.x).all() and torch.isfinite(g.edge_attr).all()
                  and (g.edge_index.numel() == 0 or (g.edge_index.min() >= 0 and g.edge_index.max() < g.num_nodes))
                  and torch.equal(g.x[:, :Y.N_OPS].sum(1), torch.ones(g.num_nodes))
                  and g.edge_attr.shape[0] == g.edge_index.shape[1]
                  and bool(g.y > 0) and f[:-3] == g.design_id)
            if not ok:
                bad.append(f)
        if bad:
            fails.append(f"{split}: {len(bad)} malformed graphs, e.g. {bad[:3]}")
        iso = int(sum(1 for g in gs if g.edge_index.shape[1] == 0))
        mem = sum(nbytes(g) for g in gs)
        disk = sum(os.path.getsize(os.path.join(d, f)) for f in files)
        ops = np.sum([np.bincount(g.node_op.numpy(), minlength=Y.N_OPS) for g in gs], axis=0)
        rho = spearmanr(n, y)[0] if len(gs) > 2 else float("nan")
        rep[split] = {
            "graphs": len(gs), "nodes_p50_p90_max": [int(np.percentile(n, 50)), int(np.percentile(n, 90)), int(n.max())],
            "edges_p50_p90_max": [int(np.percentile(e, 50)), int(np.percentile(e, 90)), int(e.max())],
            "edgeless_graphs": iso, "mean_nodes": float(n.mean()), "op_share": dict(zip(Y.OP_TYPES, (ops / ops.sum()).round(4).tolist())),
            "mutant_proxy_share": float(np.mean([int(g.is_mutant_proxy) for g in gs])),
            "disk_MB": round(disk / 1e6, 2), "tensor_MB": round(mem / 1e6, 2), "load_s": round(load_s, 2),
            "spearman(n_nodes, power)": round(float(rho), 4),
        }
        all_ids[split] = {re.match(r"(\d+)_", g.design_id).group(1) for g in gs}
        if iso:
            warns.append(f"{split}: {iso} graphs have no edges")
    leak = {f"{a}&{b}": len(all_ids[a] & all_ids[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
            if a in all_ids and b in all_ids}
    rep["shared_base_designs_across_splits"] = leak
    if leak.get("train&test"):
        warns.append(f"base-design leakage: {leak} (random split of mutants; see report)")

    try:  # batch collation + loader round trip
        sets, loaders = make_loaders(batch_size=16)
        b = next(iter(loaders["train"]))
        assert b.x.shape[1] == 22 and b.edge_attr.shape[1] == 3 and b.y.shape[0] == b.num_graphs
        rep["batch_example"] = {"graphs": b.num_graphs, "nodes": b.num_nodes, "edges": int(b.edge_index.shape[1])}
    except Exception as ex:  # noqa: BLE001
        fails.append(f"loader: {ex}")

    out = os.path.join(GRAPH_ROOT, "verify_report.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    for w in warns:
        print("WARN :", w)
    for x in fails:
        print("FAIL :", x)
    print("RESULT:", "FAIL" if fails else "PASS", f"-> {out}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
