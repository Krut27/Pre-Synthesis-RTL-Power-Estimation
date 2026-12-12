"""Yosys word-level netlist (write_json) -> PyTorch Geometric graph.

Graph definition (SPRINT_2_PLAN.md, Module 1):
  * node  = one Yosys operator cell ($add, $mux, $dff, ...); primary I/O are NOT nodes
  * edge  = driver cell -> sink cell, one edge per (driver, sink, wire class); the edge
            carries the number of parallel physical wires (bus width) it replaces
  * x     in R^22 : [op one-hot(13) | width | fan-in | fan-out | depth | is_seq | alpha, P1, slew, load]
  * e     in R^3  : [bus width | wire class (0 data, 1 clock, 2 reset/control) | toggle rate]

Usage:
    python scripts/yosys_to_pyg.py rtl design.v --top mod          # one RTL file -> .pt
    python scripts/yosys_to_pyg.py json netlist.json out.pt         # an existing write_json file
    python scripts/yosys_to_pyg.py dataset                          # CircuitNet splits -> data/processed/graphs/
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch_geometric.data import Data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------------------
# Feature schema
# ----------------------------------------------------------------------------------------
OP_TYPES = ["ADD", "SUB", "MUL", "MUX", "DFF", "AND", "OR", "XOR", "NOT", "SHIFT", "CMP", "BUF", "OTHER"]
OP_IDX = {n: i for i, n in enumerate(OP_TYPES)}
N_OPS = len(OP_TYPES)                       # 13
NODE_DIM = 22
EDGE_DIM = 3
(F_WIDTH, F_FANIN, F_FANOUT, F_DEPTH, F_SEQ, F_ALPHA, F_P1, F_SLEW, F_LOAD) = range(N_OPS, NODE_DIM)

WIRE_DATA, WIRE_CLOCK, WIRE_CTRL = 0, 1, 2
DEFAULT_ALPHA = 0.1      # vectorless toggle rate
DEFAULT_P1 = 0.5         # vectorless static probability
DEFAULT_SLEW = 0.5       # nominal normalised transition time (placeholder until Sprint 3 STA data)
WIDTH_NORM = 64.0        # bus widths are divided by 64 and clipped to [0, 1]
DEPTH_NORM = math.log1p(512.0)  # absolute (not per-graph) depth scale, so ripple (deep) != tree (shallow)
LOAD_NORM = math.log1p(4096.0)

_OPS = {
    "ADD": {"$add", "$alu", "$fa", "$lcu", "$macc"},
    "SUB": {"$sub", "$neg"},
    "MUL": {"$mul", "$div", "$mod", "$divfloor", "$modfloor", "$pow"},
    "MUX": {"$mux", "$pmux", "$bmux", "$demux", "$_MUX_", "$_MUX4_", "$_MUX8_", "$_MUX16_", "$_NMUX_"},
    "AND": {"$and", "$logic_and", "$reduce_and", "$_AND_", "$_NAND_", "$_ANDNOT_"},
    "OR": {"$or", "$logic_or", "$reduce_or", "$reduce_bool", "$_OR_", "$_NOR_", "$_ORNOT_"},
    "XOR": {"$xor", "$xnor", "$reduce_xor", "$reduce_xnor", "$_XOR_", "$_XNOR_"},
    "NOT": {"$not", "$logic_not", "$_NOT_"},
    "SHIFT": {"$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx"},
    "CMP": {"$eq", "$ne", "$lt", "$le", "$gt", "$ge", "$eqx", "$nex"},
    "BUF": {"$pos", "$buf", "$_BUF_", "$tribuf", "$_TBUF_"},
}
_TYPE2OP = {t: op for op, ts in _OPS.items() for t in ts}
_SEQ_RE = re.compile(r"^\$(a?dff|sdff|dffsr|aldff|dlatch|adlatch|dlatchsr|sr|ff|aff|_a?dff|_sdff|_dlatch|_dffsr|_aldff|_sr_|_ff_)", re.I)
_MEM_TYPES = {"$mem", "$mem_v2", "$memrd", "$memrd_v2", "$memwr", "$memwr_v2", "$meminit", "$meminit_v2"}
_SKIP_TYPES = {"$assert", "$assume", "$cover", "$live", "$fair", "$check", "$print", "$scopeinfo",
               "$specify2", "$specify3", "$specrule", "$initstate", "$anyconst", "$anyseq",
               "$allconst", "$allseq", "$equiv"}

_CLOCK_PORTS = {"CLK", "C", "RD_CLK", "WR_CLK"}
_CTRL_PORTS = {"ARST", "SRST", "EN", "S", "R", "SET", "CLR", "ALOAD", "AD", "RD_EN", "WR_EN", "RD_ARST",
               "RD_SRST", "E", "CE", "RST", "PRE"}
_OUT_PORTS_FALLBACK = {"Y", "Q", "QN", "CO", "X", "RD_DATA", "DO", "O"}


def classify_cell(ctype):
    """Return (op_index, is_sequential) for a Yosys cell type, or None if the cell is not a datapath node."""
    if ctype in _SKIP_TYPES:
        return None
    if ctype in _MEM_TYPES:
        return OP_IDX["OTHER"], True
    if _SEQ_RE.match(ctype):
        return OP_IDX["DFF"], True
    return OP_IDX[_TYPE2OP.get(ctype, "OTHER")], False


def wire_class(ctype, port):
    """Edge class of the net entering `port` of a cell of type `ctype`."""
    if port in _CLOCK_PORTS:
        return WIRE_CLOCK
    if ctype.startswith("$dlatch") or ctype.startswith("$adlatch") or ctype.startswith("$_DLATCH"):
        if port == "EN" or port == "E":
            return WIRE_CLOCK
    if port in _CTRL_PORTS:
        return WIRE_CTRL
    return WIRE_DATA


def _is_net(b):
    return isinstance(b, int)


# ----------------------------------------------------------------------------------------
# Yosys JSON -> PyG Data
# ----------------------------------------------------------------------------------------
def pick_top(modules, top=None):
    if top and top in modules:
        return top
    for name, m in modules.items():
        if str(m.get("attributes", {}).get("top", "0")).strip("0 ") not in ("", ):
            return name
    if len(modules) == 1:
        return next(iter(modules))
    return max(modules, key=lambda n: len(modules[n].get("cells", {})))


def _depths(n, edge_u, edge_v, is_seq):
    """Longest combinational path (in operators) from a primary input / register output.

    Edges leaving a register are cut (a register output restarts the path at depth 0), so the
    graph is a DAG except for true combinational loops, whose unresolved nodes keep their
    partial depth.
    """
    succ = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in zip(edge_u, edge_v):
        if is_seq[u] or u == v:
            continue
        succ[u].append(v)
        indeg[v] += 1
    depth = [0] * n
    stack = [i for i in range(n) if indeg[i] == 0]
    while stack:
        u = stack.pop()
        du = depth[u] + 1
        for v in succ[u]:
            if du > depth[v]:
                depth[v] = du
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    return depth


def netlist_to_graph(netlist, top=None, design_id=""):
    """Convert a parsed Yosys `write_json` dict into a `torch_geometric.data.Data` graph."""
    modules = netlist["modules"]
    top = pick_top(modules, top)
    mod = modules[top]

    names, op, seq, width = [], [], [], []
    drivers = {}           # net bit id -> node index
    sink_ports = []        # (node, ctype, port, bits)
    for cname, cell in mod.get("cells", {}).items():
        ctype = cell["type"]
        cls = classify_cell(ctype)
        if cls is None:
            continue
        conns = cell.get("connections", {})
        dirs = cell.get("port_directions") or {p: ("output" if p in _OUT_PORTS_FALLBACK else "input") for p in conns}
        idx = len(names)
        names.append(cname)
        op.append(cls[0])
        seq.append(cls[1])
        dw = [len(b) for p, b in conns.items() if p not in _CTRL_PORTS and p not in _CLOCK_PORTS]
        w = max(dw) if dw else 1
        if ctype in ("$mem", "$mem_v2"):     # storage capacity in bits, not port width
            prm = cell.get("parameters", {})
            try:
                w = max(w, int(prm["WIDTH"], 2) * int(prm["SIZE"], 2))
            except (KeyError, ValueError):
                pass
        width.append(w)
        for port, bits in conns.items():
            if dirs.get(port) == "output":
                for b in bits:
                    if _is_net(b):
                        drivers[b] = idx
            else:
                sink_ports.append((idx, ctype, port, bits))

    n = len(names)
    edges = {}   # (u, v, class) -> parallel wires
    for v, ctype, port, bits in sink_ports:
        cls = wire_class(ctype, port)
        for b in bits:
            u = drivers.get(b) if _is_net(b) else None
            if u is not None:
                edges[(u, v, cls)] = edges.get((u, v, cls), 0) + 1

    keys = sorted(edges)
    eu = [k[0] for k in keys]
    ev = [k[1] for k in keys]
    ew = [edges[k] for k in keys]
    ec = [k[2] for k in keys]

    fanin = np.zeros(n)
    fanout = np.zeros(n)
    load_bits = np.zeros(n)
    for u, v, w in zip(eu, ev, ew):
        fanout[u] += 1
        fanin[v] += 1
        load_bits[u] += w
    depth = np.array(_depths(n, eu, ev, seq), dtype=np.float64) if n else np.zeros(0)

    x = torch.zeros((n, NODE_DIM), dtype=torch.float32)
    if n:
        x[torch.arange(n), torch.tensor(op)] = 1.0
        wv = torch.tensor(width, dtype=torch.float32)
        x[:, F_WIDTH] = (wv / WIDTH_NORM).clamp(max=1.0)
        x[:, F_FANIN] = torch.from_numpy(np.log2(1.0 + fanin)).float()
        x[:, F_FANOUT] = torch.from_numpy(np.log2(1.0 + fanout)).float()
        x[:, F_DEPTH] = torch.from_numpy(np.log1p(depth) / DEPTH_NORM).float().clamp(max=1.0)
        x[:, F_SEQ] = torch.tensor(seq, dtype=torch.float32)
        x[:, F_ALPHA] = DEFAULT_ALPHA
        x[:, F_P1] = DEFAULT_P1
        x[:, F_SLEW] = DEFAULT_SLEW
        x[:, F_LOAD] = torch.from_numpy(np.log1p(load_bits) / LOAD_NORM).float().clamp(max=1.0)

    edge_index = torch.tensor([eu, ev], dtype=torch.long) if eu else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.zeros((len(eu), EDGE_DIM), dtype=torch.float32)
    if eu:
        edge_attr[:, 0] = (torch.tensor(ew, dtype=torch.float32) / WIDTH_NORM).clamp(max=1.0)
        edge_attr[:, 1] = torch.tensor(ec, dtype=torch.float32)
        edge_attr[:, 2] = DEFAULT_ALPHA

    pi_bits = sum(len(p["bits"]) for p in mod.get("ports", {}).values() if p["direction"] == "input")
    po_bits = sum(len(p["bits"]) for p in mod.get("ports", {}).values() if p["direction"] == "output")
    max_depth = float(depth.max()) if n else 0.0
    data = Data(
        x=x, edge_index=edge_index, edge_attr=edge_attr,
        node_op=torch.tensor(op, dtype=torch.long),
        node_width=torch.tensor(width, dtype=torch.long),
        node_depth=torch.tensor(depth, dtype=torch.long) if n else torch.zeros(0, dtype=torch.long),
        graph_attr=torch.tensor([[n, len(eu), sum(seq), max_depth, pi_bits, po_bits, sum(width)]],
                                dtype=torch.float32),
        design_id=design_id, top=top,
    )
    data.num_nodes = n
    return data


GRAPH_ATTR_NAMES = ["n_nodes", "n_edges", "n_seq", "max_depth", "pi_bits", "po_bits", "sum_width"]


# ----------------------------------------------------------------------------------------
# Running Yosys
# ----------------------------------------------------------------------------------------
def find_yosys():
    """Native yosys if present, else the pip-installable YoWASP build."""
    for cand in (os.environ.get("YOSYS"), shutil.which("yosys"), shutil.which("yowasp-yosys"),
                 os.path.join(os.path.dirname(sys.executable), "yowasp-yosys.exe"),
                 os.path.join(os.path.dirname(sys.executable), "yowasp-yosys")):
        if cand and os.path.exists(cand):
            return cand
    raise RuntimeError("yosys not found: install it, set $YOSYS, or `pip install yowasp-yosys`")


def run_yosys(verilog, top=None, out_json=None, timeout=300, extra_src=(), bit_blast=False):
    """Elaborate `verilog` into word-level JSON. Returns the path of the written JSON.

    Equivalent to `prep -top T -flatten; opt; memory -nomap; write_json`. `memory -nomap` keeps
    memories as single word-level cells; the plain `memory` pass of the plan would blow every
    RAM up into thousands of flip-flops and muxes. The WASM Yosys build can only see its working
    directory, so the files are staged into a temp dir under the repo and run with cwd there.
    """
    exe = find_yosys()
    stage_root = os.path.join(ROOT, "data", "interim", "yosys_stage")
    os.makedirs(stage_root, exist_ok=True)
    work = tempfile.mkdtemp(dir=stage_root)
    try:
        srcs = []
        for i, f in enumerate([verilog, *extra_src]):
            dst = f"src{i}.v"
            shutil.copyfile(f, os.path.join(work, dst))
            srcs.append(dst)
        top_arg = f"-top {top}" if top else "-auto-top"
        out = os.path.join(work, "out.json")
        opt_passes = ["techmap", "opt -fast"] if bit_blast else ["opt"]
        # SystemVerilog first; plain Verilog-2001 as fallback because many corpus files use
        # SV keywords (`logic`, `rand`) as ordinary identifiers.
        for dialect in ("-sv", ""):
            script = "; ".join([
                f"read_verilog {dialect} -defer " + " ".join(srcs),
                f"hierarchy -check {top_arg}",
                "prep " + (f"-top {top} " if top else "") + "-flatten",
            ] + opt_passes + ["memory -nomap", "opt_clean", "write_json out.json"])
            r = subprocess.run([exe, "-q", "-p", script], cwd=work, capture_output=True, text=True, timeout=timeout)
            if r.returncode == 0 and os.path.exists(out):
                break
        else:
            raise RuntimeError("yosys failed: " + (r.stderr or r.stdout).strip().splitlines()[-1][:300])
        dest = out_json or os.path.join(work, "..", "last.json")
        shutil.move(out, dest)
        return dest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def rtl_to_graph(verilog, top=None, design_id="", keep_json=None, bit_blast=False):
    j = run_yosys(verilog, top, out_json=keep_json or os.path.join(tempfile.gettempdir(), f"y_{os.getpid()}.json"), bit_blast=bit_blast)
    try:
        with open(j) as f:
            nl = json.load(f)
    finally:
        if not keep_json:
            os.remove(j)
    return netlist_to_graph(nl, top, design_id or os.path.splitext(os.path.basename(verilog))[0])


# ----------------------------------------------------------------------------------------
# CircuitNet dataset conversion
# ----------------------------------------------------------------------------------------
_ID_RE = re.compile(r"^(\d+)_(.*?)(?:\.e(\d+))?$")


def parse_design_id(design_id):
    """'2553_nfa_x.e3' -> ('2553', 'nfa_x', 3); '2612_register' -> ('2612', 'register', None)."""
    m = _ID_RE.match(design_id)
    if not m:
        raise ValueError(f"unrecognised design id {design_id!r}")
    return m.group(1), m.group(2), (int(m.group(3)) if m.group(3) is not None else None)


def index_rtl(raw_root):
    """number -> RTL path; base-design RTL wins over the augment copy when both exist."""
    idx = {}
    for sub in ("dataset_augment/RTL", "dataset/RTL"):
        d = os.path.join(raw_root, "circuitNetv3", *sub.split("/"))
        if os.path.isdir(d):
            for f in os.listdir(d):
                m = re.match(r"(\d+)\.(.+)\.v$", f)
                if m:
                    idx[m.group(1)] = os.path.join(d, f)
    return idx


def guess_top(rtl_path, name_hint):
    """Top module: the module named like the design, else the last module declared in the file."""
    with open(rtl_path, errors="ignore") as f:
        mods = re.findall(r"^\s*module\s+\\?([A-Za-z_][\w$]*)", f.read(), re.M)
    if name_hint in mods:
        return name_hint
    return None   # let Yosys -auto-top decide


def _convert_rtl(args):
    num, name, rtl = args
    try:
        return num, rtl_to_graph(rtl, guess_top(rtl, name), num + "_" + name), None
    except Exception as e:   # noqa: BLE001 - report every failure, never abort the batch
        return num, None, str(e)[:300]


def build_dataset(processed_dir=None, raw_root=None, out_root=None, limit=None, workers=None,
                  splits=("train", "val", "test")):
    """Convert every design of the CircuitNet split CSVs into one `.pt` graph.

    CircuitNet ships RTL only for the *base* design; the AST mutants (`<id>_<name>.eK`) have a
    netlist and power label but no RTL (ast_mutator.py is unseeded, so they cannot be regenerated).
    Each mutant therefore reuses its base design's graph with its own label and
    `is_mutant_proxy = 1`. Each unique RTL file is elaborated once.
    """
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from tqdm import tqdm

    processed_dir = processed_dir or os.path.join(ROOT, "data", "processed")
    raw_root = raw_root or os.path.join(ROOT, "data", "circuitnet_raw")
    out_root = out_root or os.path.join(processed_dir, "graphs")
    rtl = index_rtl(raw_root)
    if not rtl:
        raise SystemExit(f"no RTL under {raw_root}; run scripts/fetch_circuitnet_subset.py first")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    dfs = {}
    for split in splits:
        df = pd.read_csv(os.path.join(processed_dir, f"{split}.csv"))
        dfs[split] = df.head(limit) if limit else df
    nums = {}
    for df in dfs.values():
        for d in df.design_id:
            num, name, _ = parse_design_id(d)
            if num in rtl:
                nums.setdefault(num, name)
    print(f"{len(nums)} unique RTL files to elaborate with {workers} workers")
    graphs, errors = {}, {}
    with ProcessPoolExecutor(workers) as ex:
        for num, g, err in tqdm(ex.map(_convert_rtl, [(n, nm, rtl[n]) for n, nm in nums.items()]), total=len(nums)):
            if g is not None:
                graphs[num] = g
            else:
                errors[num] = err

    report = []
    for split, df in dfs.items():
        os.makedirs(os.path.join(out_root, split), exist_ok=True)
        for r in df.itertuples():
            num, _, _ = parse_design_id(r.design_id)
            g0 = graphs.get(num)
            if g0 is None:
                report.append((split, r.design_id, errors.get(num, "no RTL for design number"), 0, 0))
                continue
            g = g0.clone()
            g.design_id = r.design_id
            g.y = torch.tensor([[float(r.total_power_mW)]], dtype=torch.float32)
            g.is_mutant_proxy = torch.tensor([int(r.is_augmented)])
            torch.save(g, os.path.join(out_root, split, r.design_id + ".pt"))
            report.append((split, r.design_id, None, g.num_nodes, g.edge_index.shape[1]))
    rep = pd.DataFrame(report, columns=["split", "design_id", "error", "n_nodes", "n_edges"])
    rep.to_csv(os.path.join(out_root, "build_report.csv"), index=False)
    print("converted per split:\n", rep.error.isna().groupby(rep.split).sum().to_string())
    print(f"failures: {rep.error.notna().sum()} (see {os.path.join(out_root, 'build_report.csv')})")
    return rep

# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rtl"); a.add_argument("verilog"); a.add_argument("--top"); a.add_argument("--out")
    b = sub.add_parser("json"); b.add_argument("netlist"); b.add_argument("out"); b.add_argument("--top")
    c = sub.add_parser("dataset"); c.add_argument("--limit", type=int); c.add_argument("--workers", type=int)
    c.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    if args.cmd == "rtl":
        g = rtl_to_graph(args.verilog, args.top)
        print(g)
        if args.out:
            torch.save(g, args.out)
    elif args.cmd == "json":
        with open(args.netlist) as f:
            g = netlist_to_graph(json.load(f), args.top, os.path.basename(args.netlist))
        torch.save(g, args.out)
        print(g)
    else:
        build_dataset(limit=args.limit, workers=args.workers, splits=args.splits)


if __name__ == "__main__":
    main()
