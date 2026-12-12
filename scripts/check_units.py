import re

lib_file = "data/custom/nangate45/NangateOpenCellLibrary_typical.lib"
with open(lib_file, "r") as f:
    text = f.read(5000)

units = re.findall(r'(\w+_unit\s*:\s*"[^"]+")', text)
for u in units:
    print(u)

