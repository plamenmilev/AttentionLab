"""Percent-скрипт → .ipynb, без външни зависимости.

`attentionlab_facebook.py` е източникът; ноутбукът е производен от него. Живее
тук, а не във временна папка, защото при всяка поправка в скрипта ноутбукът
трябва да се пресглоби — иначе двата се разминават мълчаливо.

    python vre/build_notebook.py vre/attentionlab_facebook.py vre/AttentionLab_Facebook.ipynb
"""

import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])

cells = []
kind = "code"
buffer: list[str] = []


def flush():
    if not buffer:
        return
    body = "".join(buffer).strip("\n")
    if not body:
        return
    if kind == "markdown":
        text = "\n".join(
            line[2:] if line.startswith("# ") else line.lstrip("#")
            for line in body.splitlines()
        )
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    else:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": body.splitlines(True),
            }
        )


for line in source.read_text(encoding="utf-8").splitlines(keepends=True):
    stripped = line.rstrip("\n")
    if stripped.startswith("# %%"):
        flush()
        buffer = []
        kind = "markdown" if "[markdown]" in stripped else "code"
        continue
    buffer.append(line)
flush()

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{target.name}: {len(cells)} клетки")
