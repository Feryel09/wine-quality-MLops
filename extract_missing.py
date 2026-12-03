import json

with open("wine_lab_complet_final_v2 (1).ipynb", "r", encoding="utf-8") as f:
    notebook = json.load(f)

for i in range(64, 67):
    cell = notebook["cells"][i]
    print(f"\n{'='*40}\nCELL {i} - {cell['cell_type']}\n{'='*40}")
    print("".join(cell["source"]))
