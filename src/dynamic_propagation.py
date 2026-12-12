"""Dynamic switching activity and signal probability propagation on RTL DFGs (Increment 3).

Computes transition density alpha_v in [0, 2.0] and static duty cycle P1_v in [0, 1.0]
via topological Boolean signal propagation with glitch accumulation.
"""
import torch
import numpy as np

OP_ADD, OP_SUB, OP_MUL, OP_MUX, OP_DFF, OP_AND, OP_OR, OP_XOR, OP_NOT, OP_SHIFT, OP_CMP, OP_BUF, OP_OTHER = range(13)

def compute_dynamic_activity(data, default_alpha_in=0.25, default_p1_in=0.5):
    """
    Propagates switching activity alpha_v and static probability P1_v topologically.
    Returns:
        alpha: [N] tensor of transition rates (transitions / cycle)
        p1: [N] tensor of signal probabilities
        dyn_power_proxy: [1] scalar proxy for physical dynamic switching power
    """
    num_nodes = data.x.size(0)
    if num_nodes == 0:
        return torch.zeros(0), torch.zeros(0), torch.tensor([0.0])

    node_op = data.node_op if hasattr(data, 'node_op') else data.x[:, :13].argmax(dim=1)
    node_depth = data.node_depth.float() if hasattr(data, 'node_depth') else torch.zeros(num_nodes)
    fanout = data.x[:, 15].float()  # F_FANOUT
    width = data.x[:, 13].float().clamp_min(1.0) # F_WIDTH

    row, col = data.edge_index # row -> col (u -> v)
    
    # In-degrees
    in_degree = torch.zeros(num_nodes, dtype=torch.long)
    in_degree.scatter_add_(0, col, torch.ones_like(col, dtype=torch.long))

    # Initialize alphas and P1s
    p1 = torch.full((num_nodes,), default_p1_in, dtype=torch.float32)
    alpha = torch.full((num_nodes,), default_alpha_in, dtype=torch.float32)

    # Pre-build adjacency list for in-neighbors
    in_edges = [[] for _ in range(num_nodes)]
    for u, v in zip(row.tolist(), col.tolist()):
        in_edges[v].append(u)

    # Sort nodes by combinational depth (topological order)
    sorted_nodes = torch.argsort(node_depth).tolist()

    for v in sorted_nodes:
        preds = in_edges[v]
        op = int(node_op[v])

        if not preds:
            # Primary input or register without driven input in this slice
            if op == OP_DFF:
                alpha[v] = 0.20 # registered toggle
                p1[v] = 0.50
            else:
                alpha[v] = default_alpha_in
                p1[v] = default_p1_in
            continue

        # In-neighbor probabilities and alphas
        p_in = [p1[u].item() for u in preds]
        a_in = [alpha[u].item() for u in preds]

        if op == OP_NOT:
            p_out = 1.0 - p_in[0]
            a_out = a_in[0]
        elif op == OP_AND:
            p_out = float(np.prod(p_in))
            # Transition density
            a_out = 2.0 * p_out * (1.0 - p_out)
        elif op == OP_OR:
            p_out = 1.0 - float(np.prod([1.0 - p for p in p_in]))
            a_out = 2.0 * p_out * (1.0 - p_out)
        elif op == OP_XOR:
            # For XOR, toggles add (with correlation reduction)
            p_out = 0.5
            a_out = min(sum(a_in), 1.5)
        elif op == OP_MUX:
            # S ? B : A
            if len(preds) >= 3:
                ps, pb, pa = p_in[0], p_in[1], p_in[2]
                as_, ab, aa = a_in[0], a_in[1], a_in[2]
            elif len(preds) == 2:
                ps, pb, pa = 0.5, p_in[0], p_in[1]
                as_, ab, aa = 0.1, a_in[0], a_in[1]
            else:
                ps, pb, pa = 0.5, p_in[0], 0.5
                as_, ab, aa = 0.1, a_in[0], 0.1
            p_out = ps * pb + (1.0 - ps) * pa
            a_out = ps * ab + (1.0 - ps) * aa + abs(pb - pa) * as_
        elif op in (OP_ADD, OP_SUB):
            # Arithmetic: carry & sum bits
            p_out = 0.5
            # Adder glitch factor: depth increases spurious toggles
            glitch_factor = 1.0 + 0.08 * min(float(node_depth[v]), 20.0)
            a_out = min(np.mean(a_in) * glitch_factor, 1.8)
        elif op == OP_MUL:
            # Partial-product cascade: high toggle, near-uniform output
            p_out = 0.5
            glitch_factor = 1.0 + 0.15 * min(float(node_depth[v]), 20.0)
            a_out = min(np.mean(a_in) * glitch_factor * 1.3, 1.8)
        elif op == OP_DFF:
            # DFF cuts glitching and syncs to clock
            p_out = p_in[0] if preds else 0.5
            a_out = 2.0 * p_out * (1.0 - p_out)
        else:
            p_out = np.mean(p_in)
            a_out = np.mean(a_in)

        p1[v] = float(np.clip(p_out, 0.01, 0.99))
        alpha[v] = float(np.clip(a_out, 0.005, 2.0))

    # Physical dynamic switching power proxy:
    # P_dyn ~ sum_v alpha_v * (C_gate(op) * width_v + C_wire * fanout_v)
    c_gate = torch.where(node_op == OP_DFF, 4.0, torch.where(node_op == OP_MUX, 2.0, 1.0))
    cap_est = c_gate * width + 0.5 * fanout
    dyn_proxy = (alpha * cap_est).sum().unsqueeze(0)

    return alpha, p1, dyn_proxy

