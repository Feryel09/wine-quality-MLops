import json

with open("wine_lab_complet_final_v2 (1).ipynb", "r", encoding="utf-8") as f:
    notebook = json.load(f)

for i in range(46, 64):
    cell = notebook["cells"][i]
    if cell["cell_type"] == "code":
        print(f"\n{'='*40}\nCELL {i}\n{'='*40}")
        print("".join(cell["source"]))
