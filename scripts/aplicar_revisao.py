"""Aplica a revisão manual do dataset: remove as perguntas marcadas 'n' e aceita gabaritos editados no CSV.

Uso: python scripts/aplicar_revisao.py
"""
import csv
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "dados" / "dataset.jsonl"
REVISAO = RAIZ / "dados" / "revisao_dataset.csv"

itens = {json.loads(l)["id"]: json.loads(l) for l in open(DATASET, encoding="utf-8") if l.strip()}
mantidos, removidos, editados = [], 0, 0
with open(REVISAO, encoding="utf-8-sig") as f:
    for lin in csv.DictReader(f, delimiter=";"):
        it = itens.get(lin["id"])
        if it is None:
            continue
        if lin["ok (s/n)"].strip().lower().startswith("n"):
            removidos += 1
            continue
        if lin["gabarito"].strip() and lin["gabarito"].strip() != it["gabarito"]:
            it["gabarito"] = lin["gabarito"].strip(); editados += 1
        if lin["pergunta"].strip() != it["pergunta"]:
            it["pergunta"] = lin["pergunta"].strip(); editados += 1
        mantidos.append(it)
with open(DATASET, "w", encoding="utf-8") as f:
    for it in mantidos:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print(f"Mantidos {len(mantidos)}, removidos {removidos}, campos editados {editados}.")
