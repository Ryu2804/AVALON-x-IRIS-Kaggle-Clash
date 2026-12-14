"""Convert the percent-format full_run.py into full_run.ipynb (markdown cells from '# %% [markdown]' blocks)."""
import json, sys
from pathlib import Path
src = Path(sys.argv[1] if len(sys.argv) > 1 else "full_run.py").read_text().splitlines()
cells, cur, kind = [], [], None
def flush():
    if kind is None: return
    while cur and not cur[-1].strip(): cur.pop()
    if kind == "markdown":
        text = [l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l) for l in cur]
        cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(text)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "\n".join(cur)})
for line in src:
    if line.startswith("# %%"):
        flush(); cur = []; kind = "markdown" if "[markdown]" in line else "code"; continue
    cur.append(line)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(sys.argv[2] if len(sys.argv) > 2 else "full_run.ipynb"); out.write_text(json.dumps(nb, indent=1, ensure_ascii=False)); print("cells", len(cells), "written to", out)
