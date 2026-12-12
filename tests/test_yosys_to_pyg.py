import os
import random
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import gen_adders  # noqa: E402
import yosys_to_pyg as Y  # noqa: E402

try:
    Y.find_yosys()
    HAVE_YOSYS = True
except RuntimeError:
    HAVE_YOSYS = False
needs_yosys = pytest.mark.skipif(not HAVE_YOSYS, reason="yosys not installed")


def cell(ctype, **conns):
    dirs = {p: ("output" if p in ("Y", "Q") else "input") for p in conns}
    return {"type": ctype, "port_directions": dirs, "connections": conns, "parameters": {}}


def nl(cells, ports=None):
    return {"modules": {"m": {"ports": ports or {}, "cells": cells, "netnames": {}}}}


def test_schema_and_ranges():
    g = Y.netlist_to_graph(nl({
        "a": cell("$add", A=[2, 3], B=[4, 5], Y=[6, 7]),
        "r": cell("$dff", CLK=[1], D=[6, 7], Q=[8, 9]),
        "x": cell("$xor", A=[8, 9], B=[6, 7], Y=[10, 11]),
    }))
    assert g.x.shape == (3, Y.NODE_DIM) == (3, 22)
    assert g.edge_attr.shape[1] == Y.EDGE_DIM == 3
    assert torch.equal(g.x[:, :Y.N_OPS].sum(1), torch.ones(3))
    assert g.x[0, Y.OP_IDX["ADD"]] == 1 and g.x[1, Y.OP_IDX["DFF"]] == 1 and g.x[2, Y.OP_IDX["XOR"]] == 1
    assert g.x[:, Y.F_SEQ].tolist() == [0, 1, 0]
    assert torch.allclose(g.x[:, Y.F_ALPHA], torch.tensor(0.1)) and torch.allclose(g.x[:, Y.F_P1], torch.tensor(0.5))
    assert torch.isfinite(g.x).all() and g.x.min() >= 0 and g.x.max() <= 2.0
    # a->r (2 wires), a->x (2 wires), r->x (2 wires); PI/clock drivers contribute no edge
    assert g.edge_index.shape[1] == 3 and (g.edge_attr[:, 0] == 2 / 64).all()
    assert (g.edge_attr[:, 2] == 0.1).all()


def test_depth_cuts_at_registers():
    # counter: add -> dff -> add (feedback). Must terminate, depth of the adder stays 0.
    g = Y.netlist_to_graph(nl({
        "a": cell("$add", A=[2], B=[3], Y=[4]),
        "r": cell("$dff", CLK=[1], D=[4], Q=[2]),
    }))
    assert g.node_depth.tolist() == [0, 1]


def test_wire_classes():
    g = Y.netlist_to_graph(nl({
        "gate": cell("$and", A=[2], B=[3], Y=[4]),
        "sel": cell("$eq", A=[5], B=[6], Y=[7]),
        "m": cell("$mux", A=[8], B=[9], S=[7], Y=[10]),
        "r": cell("$adff", CLK=[4], ARST=[11], D=[10], Q=[12]),
    }))
    by = {(int(u), int(v)): int(c) for (u, v), c in zip(g.edge_index.t().tolist(), g.edge_attr[:, 1])}
    assert by[(0, 3)] == Y.WIRE_CLOCK      # gated clock drives CLK
    assert by[(1, 2)] == Y.WIRE_CTRL       # compare drives mux select
    assert by[(2, 3)] == Y.WIRE_DATA


@pytest.mark.parametrize("ctype,op,seq", [
    ("$add", "ADD", 0), ("$sub", "SUB", 0), ("$mul", "MUL", 0), ("$pmux", "MUX", 0), ("$sdffe", "DFF", 1),
    ("$dlatch", "DFF", 1), ("$reduce_or", "OR", 0), ("$shiftx", "SHIFT", 0), ("$ge", "CMP", 0),
    ("$mem_v2", "OTHER", 1), ("$lut", "OTHER", 0), ("$_NAND_", "AND", 0), ("$_DFF_P_", "DFF", 1),
])
def test_classify(ctype, op, seq):
    assert Y.classify_cell(ctype) == (Y.OP_IDX[op], bool(seq))


def test_skips_assertions():
    assert Y.classify_cell("$assert") is None
    g = Y.netlist_to_graph(nl({"c": cell("$assert", A=[2], EN=[3])}))
    assert g.num_nodes == 0 and g.x.shape == (0, 22)


def test_parse_design_id():
    assert Y.parse_design_id("2612_register") == ("2612", "register", None)
    assert Y.parse_design_id("2553_nfa_accept_samples_generic_hw_result_ram.e0") == (
        "2553", "nfa_accept_samples_generic_hw_result_ram", 0)


@pytest.mark.parametrize("n", [8, 16, 32])
def test_brent_kung_is_a_correct_adder(n):
    ops = gen_adders.brent_kung_plan(n)
    for _ in range(300):
        a, b = random.getrandbits(n), random.getrandbits(n)
        g = [(a >> i) & (b >> i) & 1 for i in range(n)]
        p = [((a >> i) ^ (b >> i)) & 1 for i in range(n)]
        G, P = g[:], p[:]
        for dst, src in ops:
            G[dst], P[dst] = G[dst] | (P[dst] & G[src]), P[dst] & P[src]
        s = p[0] | sum(((p[i] ^ G[i - 1]) << i) for i in range(1, n))
        s |= G[n - 1] << n
        assert s == a + b


@needs_yosys
def test_adders_depth_ordering(tmp_path):
    out = {}
    for name, src in (("ripple32", gen_adders.ripple(32)), ("brent_kung32", gen_adders.brent_kung(32))):
        f = os.path.join(ROOT, "tests", "rtl", name + ".v")
        with open(f, "w") as fh:
            fh.write(src)
        out[name] = Y.rtl_to_graph(f, name, name)
    r, b = out["ripple32"], out["brent_kung32"]
    assert int(r.node_depth.max()) > 30 > int(b.node_depth.max()) >= 5
    assert r.x[:, Y.F_DEPTH].mean() != b.x[:, Y.F_DEPTH].mean()
    for g in out.values():
        assert torch.isfinite(g.x).all() and g.edge_index.max() < g.num_nodes


@needs_yosys
def test_rtl_roundtrip(tmp_path):
    g = Y.rtl_to_graph(os.path.join(ROOT, "tests", "rtl", "toy.v"), "t", "toy")
    assert g.num_nodes == 4
    p = tmp_path / "g.pt"
    torch.save(g, p)
    h = torch.load(p, weights_only=False)
    assert torch.equal(g.x, h.x) and torch.equal(g.edge_index, h.edge_index) and h.design_id == "toy"
