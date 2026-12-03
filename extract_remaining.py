import json

filename = "wine_lab_complet_final_v2 (1).ipynb"

with open(filename, "r", encoding="utf-8") as f:
    notebook = json.load(f)

print("Nombre total de cellules :", len(notebook["cells"]))

for i in range(64, len(notebook["cells"])):
    cell = notebook["cells"][i]
    if cell["cell_type"] == "code":
        print(f"\n{'='*40}\nCELL {i}\n{'='*40}")
        print("".join(cell["source"]))
