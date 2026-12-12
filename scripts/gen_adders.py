"""Generate structural N-bit adders for the topology-blindness benchmark (Module 3 input).

Both adders are written at bit level so Yosys keeps their carry structure:
  * ripple-carry : carry chain of depth N
  * Brent-Kung   : parallel-prefix tree of depth 2*log2(N) - 1
They compute the same function (checked by `eval_*` helpers in tests/test_adders.py).

    python scripts/gen_adders.py --bits 32 --out data/custom/adders
"""
import argparse
import os


def ripple(n):
    L = [f"module ripple{n}(input [{n-1}:0] a, input [{n-1}:0] b, output [{n-1}:0] sum, output cout);",
         f"  wire [{n}:0] c;", "  assign c[0] = 1'b0;"]
    for i in range(n):
        L += [f"  assign sum[{i}] = a[{i}] ^ b[{i}] ^ c[{i}];",
              f"  assign c[{i+1}] = (a[{i}] & b[{i}]) | (c[{i}] & (a[{i}] ^ b[{i}]));"]
    L += [f"  assign cout = c[{n}];", "endmodule", ""]
    return "\n".join(L)


def brent_kung_plan(n):
    """Prefix operations [(dst, src)] meaning (G,P)[dst] = (G,P)[dst] o (G,P)[src], in order."""
    ops, d = [], 1
    while d < n:                                   # up-sweep
        ops += [(i, i - d) for i in range(2 * d - 1, n, 2 * d)]
        d *= 2
    d //= 4
    while d >= 1:                                  # down-sweep
        ops += [(i, i - d) for i in range(3 * d - 1, n, 2 * d)]
        d //= 2
    return ops


def brent_kung(n):
    assert n & (n - 1) == 0 and n >= 4, "n must be a power of two >= 4"
    L = [f"module brent_kung{n}(input [{n-1}:0] a, input [{n-1}:0] b, output [{n-1}:0] sum, output cout);",
         f"  wire [{n-1}:0] p0 = a ^ b;", f"  wire [{n-1}:0] g0 = a & b;"]
    gname = {i: f"g0[{i}]" for i in range(n)}
    pname = {i: f"p0[{i}]" for i in range(n)}
    for k, (dst, src) in enumerate(brent_kung_plan(n)):
        gn, pn = f"g_{k}", f"p_{k}"
        L += [f"  wire {gn} = {gname[dst]} | ({pname[dst]} & {gname[src]});",
              f"  wire {pn} = {pname[dst]} & {pname[src]};"]
        gname[dst], pname[dst] = gn, pn
    L += ["  assign sum[0] = p0[0];"]
    L += [f"  assign sum[{i}] = p0[{i}] ^ {gname[i-1]};" for i in range(1, n)]
    L += [f"  assign cout = {gname[n-1]};", "endmodule", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                   "data", "custom", "adders"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, src in ((f"ripple{a.bits}", ripple(a.bits)), (f"brent_kung{a.bits}", brent_kung(a.bits))):
        with open(os.path.join(a.out, name + ".v"), "w") as f:
            f.write(src)
        print("wrote", os.path.join(a.out, name + ".v"))


if __name__ == "__main__":
    main()
