import json

filename = "wine_lab_complet_final_v2 (1).ipynb"

with open(filename, "r", encoding="utf-8") as f:
    notebook = json.load(f)

for i, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        print(f"\n{'='*60}")
        print(f"CELL {i}")
        print('='*60)
        print("".join(cell["source"]))
