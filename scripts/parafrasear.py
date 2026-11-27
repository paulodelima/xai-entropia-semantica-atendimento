"""Gera paráfrases das perguntas respondíveis (mesmo fato, mesmo gabarito, outra redação).

Uso: python scripts/parafrasear.py --por-pergunta 2
Lê/regrava dados/dataset.jsonl (faz backup em dados/dataset_original.jsonl) e recria dados/revisao_dataset.csv.
Cada item ganha o campo 'grupo' (= id da pergunta original), usado no bootstrap por fato e,
no Núcleo 3, na validação cruzada por grupo (paráfrases do mesmo fato nunca em treino e teste ao mesmo tempo).
"""
import argparse
import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATASET = RAIZ / "dados" / "dataset.jsonl"
BACKUP = RAIZ / "dados" / "dataset_original.jsonl"
REVISAO = RAIZ / "dados" / "revisao_dataset.csv"
MODELO = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
SEMENTE = 42

PROMPT = """Para cada pergunta de cliente de uma locadora de veículos abaixo, escreva {k} paráfrases que um OUTRO cliente mandaria no WhatsApp pedindo exatamente a mesma informação.
Regras: mesmo fato pedido (a resposta correta não pode mudar); varie vocabulário, ordem, registro (mais formal / bem informal / com abreviação / com contexto pessoal); não copie a original; não acrescente pedidos extras.
{lista}
Devolva APENAS um array JSON, um objeto por pergunta, na mesma ordem: [{{"i": 0, "parafrases": ["...", "..."]}}]"""


def chamar_json(cli, prompt):
    for k in range(3):
        try:
            r = cli.messages.create(model=MODELO, max_tokens=8000, messages=[{"role": "user", "content": prompt}])
            txt = "".join(b.text for b in r.content if b.type == "text")
            i, j = txt.find("["), txt.rfind("]")
            if i < 0:
                raise ValueError("resposta sem JSON: " + txt[:120])
            return json.loads(txt[i:j + 1])
        except Exception as e:  # noqa: BLE001
            print(f"  falha ({e}); tentativa {k + 1}/3")
            time.sleep(3)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-pergunta", type=int, default=2)
    ap.add_argument("--lote", type=int, default=15)
    a = ap.parse_args()
    if not BACKUP.exists():
        shutil.copy(DATASET, BACKUP)
    itens = [json.loads(l) for l in open(BACKUP, encoding="utf-8") if l.strip()]
    for it in itens:
        it["grupo"] = it["id"]
        it["origem"] = "original"
    resp = [it for it in itens if it["respondivel"]]

    import anthropic
    cli = anthropic.Anthropic()
    novos = []
    for s in range(0, len(resp), a.lote):
        lote = resp[s:s + a.lote]
        lista = "\n".join(f"{i}. {q['pergunta']}" for i, q in enumerate(lote))
        out = {d["i"]: d.get("parafrases", []) for d in chamar_json(cli, PROMPT.format(k=a.por_pergunta, lista=lista))}
        for i, q in enumerate(lote):
            for n, p in enumerate(out.get(i, [])[: a.por_pergunta], 1):
                if p.strip() and p.strip().lower() != q["pergunta"].strip().lower():
                    novos.append({**q, "id": f"{q['id']}p{n}", "pergunta": p.strip(), "origem": "parafrase"})
        print(f"  {min(s + a.lote, len(resp))}/{len(resp)} originais -> {len(novos)} paráfrases")

    todos = itens + novos
    random.Random(SEMENTE).shuffle(todos)
    with open(DATASET, "w", encoding="utf-8") as f:
        for it in todos:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(REVISAO, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "respondivel", "pergunta", "gabarito", "fato_ou_motivo", "ok (s/n)"])
        for it in sorted(todos, key=lambda x: x["id"]):
            w.writerow([it["id"], it["respondivel"], it["pergunta"], it["gabarito"], it["fato"], "s"])
    n_r = sum(x["respondivel"] for x in todos)
    print(f"OK: {len(todos)} perguntas ({n_r} respondíveis, {len(todos) - n_r} não cobertas, "
          f"{(len(todos) - n_r) / len(todos):.0%} não cobertas) -> {DATASET.name}")
    print(f"Revise {REVISAO.name} (ordenado por id: original seguido das paráfrases) e rode aplicar_revisao.py")


if __name__ == "__main__":
    main()
