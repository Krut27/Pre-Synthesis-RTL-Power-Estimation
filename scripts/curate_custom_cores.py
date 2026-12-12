"""Curate 10 target benchmark digital cores into data/custom/cores/ (Sprint 2 Module 4 & Sprint 3)."""
import os
import shutil
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_RTL = os.path.join(ROOT, "data", "circuitnet_raw", "circuitNetv3", "dataset_augment", "RTL")
DST_CORES = os.path.join(ROOT, "data", "custom", "cores")
os.makedirs(DST_CORES, exist_ok=True)

TARGET_CORES = [
    {
        "name": "picorv32_div",
        "category": "RISC-V Processor Arithmetic",
        "src_file": "1171.picorv32_pcpi_div.clk.v",
        "description": "PicoRV32 cycle-accurate multi-stage integer hardware divider"
    },
    {
        "name": "fmrv32im_cpu",
        "category": "RISC-V 32-bit CPU",
        "src_file": "6136.fmrv32im_axilm.CLK.v",
        "alt_dir": os.path.join(ROOT, "data", "circuitnet_raw", "circuitNetv3", "dataset", "RTL"),
        "description": "Full RV32IM RISC-V integer and multiplier core with AXI-Lite bus"
    },
    {
        "name": "fir_filter",
        "category": "DSP & Audio Signal Processing",
        "src_file": "1619.fir_filter.clk.v",
        "description": "Multi-tap Finite Impulse Response (FIR) digital filter"
    },
    {
        "name": "alu_64",
        "category": "General Purpose Arithmetic",
        "src_file": "1325.ALU.clk.v",
        "description": "Multi-function 64-bit ALU with arithmetic, shift, and boolean logic"
    },
    {
        "name": "cordic_core",
        "category": "Iterative Math & Trigonometry",
        "src_file": "1971.cordic.clk.v",
        "description": "Iterative CORDIC processor for sine, cosine, and vector rotations"
    },
    {
        "name": "uart_rx",
        "category": "Serial Communication",
        "src_file": "1090.uart_rx.clk.v",
        "description": "Full-featured asynchronous UART receiver with oversampling and parity"
    },
    {
        "name": "spi_ctrl",
        "category": "Serial Communication",
        "src_file": "1734.SpiCtrl.CLK.v",
        "description": "Master SPI controller with configurable clock dividers and transfer modes"
    },
    {
        "name": "aes_rcon",
        "category": "Hardware Cryptography",
        "src_file": "2825.aes_rcon.clk.v",
        "description": "Rijndael AES-128 cryptographic key scheduling and round-constant logic"
    },
    {
        "name": "sync_fifo",
        "category": "Queue & Storage",
        "src_file": "1025.fifo.clk.v",
        "description": "Synchronous circular buffer FIFO with gray-coded empty/full pointers"
    },
    {
        "name": "dalU_block",
        "category": "DSP Arithmetic Logic",
        "src_file": "1086.dALU.clk.v",
        "description": "DSP arithmetic block with barrel shifter and accumulator"
    }
]

def curate():
    manifest = []
    print("Curating 10 benchmark digital cores...")
    for item in TARGET_CORES:
        src = os.path.join(SRC_RTL, item["src_file"])
        if not os.path.exists(src) and "alt_dir" in item:
            src = os.path.join(item["alt_dir"], item["src_file"])
        
        dst_v = os.path.join(DST_CORES, f"{item['name']}.v")
        if os.path.exists(src):
            shutil.copyfile(src, dst_v)
            size_kb = os.path.getsize(dst_v) / 1024
            print(f"  [OK] {item['name']:<18} ({size_kb:5.1f} KB) -> {item['category']}")
            manifest.append({
                "core_id": item["name"],
                "category": item["category"],
                "file": f"{item['name']}.v",
                "size_kb": round(size_kb, 1),
                "description": item["description"]
            })
        else:
            print(f"  [WARN] Source not found: {src}")

    manifest_path = os.path.join(DST_CORES, "cores_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {manifest_path} ({len(manifest)}/10 cores curated successfully).")

if __name__ == "__main__":
    curate()

