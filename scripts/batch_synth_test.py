import os
import subprocess
import glob

CORES_DIR = "data/custom/cores"
NANGATE_DIR = "data/custom/nangate45"
LIB_PATH = os.path.abspath(os.path.join(NANGATE_DIR, "NangateOpenCellLibrary_typical.lib")).replace("\\", "/")

DESIGNS = [
    {"id": "picorv32_div", "v_file": os.path.join(CORES_DIR, "picorv32_div.v"), "top": "picorv32_pcpi_div"},
    {"id": "fmrv32im_cpu", "v_file": os.path.join(CORES_DIR, "fmrv32im_cpu.v"), "top": "fmrv32im_axilm"},
    {"id": "fir_filter", "v_file": os.path.join(CORES_DIR, "fir_filter.v"), "top": "fir_filter"},
    {"id": "alu_64", "v_file": os.path.join(CORES_DIR, "alu_64.v"), "top": "ALU"},
    {"id": "cordic_core", "v_file": os.path.join(CORES_DIR, "cordic_core.v"), "top": "cordic"},
    {"id": "uart_rx", "v_file": os.path.join(CORES_DIR, "uart_rx.v"), "top": "uart_rx"},
    {"id": "spi_ctrl", "v_file": os.path.join(CORES_DIR, "spi_ctrl.v"), "top": "SpiCtrl"},
    {"id": "aes_rcon", "v_file": os.path.join(CORES_DIR, "aes_rcon.v"), "top": "aes_rcon"},
    {"id": "sync_fifo", "v_file": os.path.join(CORES_DIR, "sync_fifo.v"), "top": "fifo"},
    {"id": "dalU_block", "v_file": os.path.join(CORES_DIR, "dalU_block.v"), "top": "dALU"},
    {"id": "ripple32", "v_file": "tests/rtl/ripple32.v", "top": "ripple32"},
    {"id": "brent_kung32", "v_file": "tests/rtl/brent_kung32.v", "top": "brent_kung32"},
]

for d in DESIGNS:
    cid = d["id"]
    top = d["top"]
    v_file = os.path.abspath(d["v_file"]).replace("\\", "/")
    out_v = os.path.abspath(os.path.join(CORES_DIR, f"{cid}_nangate_mapped.v")).replace("\\", "/")
    
    # Remove existing
    if os.path.exists(out_v):
        os.remove(out_v)
        
    ys_script = f"""read_verilog "{v_file}"
hierarchy -check -top {top}
proc
opt
techmap
opt
abc -liberty "{LIB_PATH}"
clean
write_verilog "{out_v}"
"""
    ys_path = os.path.abspath(os.path.join(NANGATE_DIR, f"test_{cid}.ys")).replace("\\", "/")
    with open(ys_path, "w") as f:
        f.write(ys_script)
        
    res = subprocess.run(["yowasp-yosys", ys_path], capture_output=True, text=True)
    exists = os.path.exists(out_v)
    size = os.path.getsize(out_v) if exists else 0
    print(f"{cid:<14} (top: {top:<18}): RC={res.returncode}, Generated={exists}, Size={size} bytes")
    if res.returncode != 0:
        print("  Error:", res.stderr.splitlines()[-2:] if res.stderr else "No stderr")

