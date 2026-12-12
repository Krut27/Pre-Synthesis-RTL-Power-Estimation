"""PyG dataset / loaders over the serialized RTL graphs in data/processed/graphs/{train,val,test}/.

Targets: `data.y` is total power in mW (CircuitNet only ships total power; the 3-way
switching/internal/leakage split exists only for the Sprint-3 custom cores).
"""
import os

import torch
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_ROOT = os.path.join(ROOT, "data", "processed", "graphs")
DYNAMIC_ROOT = os.path.join(ROOT, "data", "processed", "dynamic_graphs")
GRAPH_ROOT = DYNAMIC_ROOT if os.path.isdir(DYNAMIC_ROOT) else STATIC_ROOT


class PowerGraphDataset(Dataset):
    """One `.pt` Data object per design.

    in_memory=True (default) loads everything once; the whole set is small (see
    scripts/verify_graphs.py for the measured footprint).
    base_only drops the AST-mutant designs, which reuse their base design's graph.
    """

    def __init__(self, split, root=None, in_memory=True, base_only=False, transform=None, dynamic=True):
        super().__init__(None, transform)
        if root is None:
            if dynamic and os.path.isdir(os.path.join(DYNAMIC_ROOT, split)):
                root = DYNAMIC_ROOT
            elif os.path.isdir(os.path.join(STATIC_ROOT, split)):
                root = STATIC_ROOT
            else:
                root = DYNAMIC_ROOT
        d = os.path.join(root, split)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"{d} missing - run scripts/yosys_to_pyg.py dataset or scripts/annotate_dynamic_activity.py")
        self.paths = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".pt"))
        self._cache = None
        if in_memory or base_only:
            data = [torch.load(p, weights_only=False) for p in self.paths]
            if base_only:
                keep = [i for i, g in enumerate(data) if int(g.is_mutant_proxy) == 0]
                data = [data[i] for i in keep]
                self.paths = [self.paths[i] for i in keep]
            self._cache = data if in_memory else None

    def len(self):
        return len(self.paths)

    def __len__(self):
        return len(self.paths)

    def get(self, idx):
        return self._cache[idx] if self._cache is not None else torch.load(self.paths[idx], weights_only=False)


def make_loaders(batch_size=32, root=GRAPH_ROOT, base_only=False, num_workers=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    sets = {s: PowerGraphDataset(s, root, base_only=base_only) for s in ("train", "val", "test")}
    loaders = {
        "train": DataLoader(sets["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=g),
        "val": DataLoader(sets["val"], batch_size=batch_size, num_workers=num_workers),
        "test": DataLoader(sets["test"], batch_size=batch_size, num_workers=num_workers),
    }
    return sets, loaders
