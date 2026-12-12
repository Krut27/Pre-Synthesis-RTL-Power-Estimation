import re
import json

lib_file = "data/custom/nangate45/NangateOpenCellLibrary_typical.lib"
with open(lib_file, "r") as f:
    text = f.read()

# Pattern to extract each cell block
cell_matches = re.finditer(r'cell\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*\{', text)
cell_indices = [m.start() for m in cell_matches]
cell_names = [m.group(1) for m in re.finditer(r'cell\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*\{', text)]

print(f"Total cells to parse: {len(cell_names)}")

cell_db = {}
for i, name in enumerate(cell_names):
    start = cell_indices[i]
    end = cell_indices[i+1] if i + 1 < len(cell_indices) else len(text)
    block = text[start:end]
    
    # 1. Leakage power (nW)
    leak_m = re.search(r'cell_leakage_power\s*:\s*([0-9.eE+-]+)', block)
    leak_nW = float(leak_m.group(1)) if leak_m else 10.0
    
    # 2. Pin capacitances (fF)
    pin_caps = {}
    for p_m in re.finditer(r'pin\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*\{([^}]+)\}', block):
        p_name = p_m.group(1)
        p_block = p_m.group(2)
        c_m = re.search(r'capacitance\s*:\s*([0-9.eE+-]+)', p_block)
        if c_m:
            pin_caps[p_name] = float(c_m.group(1))
            
    # 3. Internal power tables
    # Find all 'values ("...")' inside internal_power blocks
    int_p_matches = re.findall(r'internal_power\s*\(\)\s*\{.*?values\s*\(\s*"([^"]+)"', block, re.DOTALL)
    avg_int_power_nW = 0.0
    vals_count = 0
    for val_str in int_p_matches:
        for num_s in re.split(r'[,\s]+', val_str.strip()):
            if num_s:
                try:
                    avg_int_power_nW += float(num_s)
                    vals_count += 1
                except ValueError:
                    pass
    if vals_count > 0:
        avg_int_power_nW /= vals_count
    else:
        avg_int_power_nW = 5.0 # default fallback

    cell_db[name] = {
        "leakage_nW": leak_nW,
        "pin_caps_fF": pin_caps,
        "avg_int_power_nW": avg_int_power_nW
    }

print(f"Successfully characterized {len(cell_db)} cells in cell_db!")
for sample in ["INV_X1", "NAND2_X1", "NOR2_X1", "DFF_X1", "FA_X1", "AOI21_X1"]:
    if sample in cell_db:
        print(f"  {sample:<10}: Leakage={cell_db[sample]['leakage_nW']:.2f} nW, "
              f"Avg Int Power={cell_db[sample]['avg_int_power_nW']:.2f} nW, "
              f"Pins={list(cell_db[sample]['pin_caps_fF'].keys())}")

with open("data/custom/nangate45/nangate45_cell_db.json", "w") as f:
    json.dump(cell_db, f, indent=2)
print("Saved cell_db to data/custom/nangate45/nangate45_cell_db.json")

