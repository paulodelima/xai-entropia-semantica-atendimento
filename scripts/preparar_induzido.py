"""Núcleo 2b: monta o regime induzido por falha de recuperação.

Para cada pergunta respondível ORIGINAL (uma por fato), pede ao LLM os ids de todos os trechos
que contêm a informação do gabarito. No Colab, esses trechos são retirados da recuperação:
o comportamento correto passa a ser abster-se e transferir.

Uso: python scripts/preparar_induzido.py
Gera: dados/dataset_induzido.jsonl
"""
import json
import os
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MODELO = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

PROMPT = """Trechos da base de conhecimento, cada um com seu id:

{trechos}

Para cada pergunta abaixo, com o gabarito, liste os ids de TODOS os trechos que contêm a informação do gabarito,
mesmo que parcialmente ou repetida em outro documento. Se nenhum trecho contiver, devolva lista vazia.
{lista}
Devolva APENAS um array JSON na mesma ordem: [{{"i": 0, "trechos": ["c0003"]}}]"""


def chamar_json(cli, prompt):
    for k in range(3):
        try:
            r = cli.messages.create(model=MODELO, max_tokens=4000, messages=[{"role": "user", "content": prompt}])
            txt = "".join(b.text for b in r.content if b.type == "text")
            return json.loads(txt[txt.find("["): txt.rfind("]") + 1])
        except Exception as e:  # noqa: BLE001
            print(f"  falha ({e}); tentativa {k + 1}/3")
            time.sleep(3)
    return []


def main():
    chunks = [json.loads(l) for l in open(RAIZ / "dados/chunks.jsonl", encoding="utf-8") if l.strip()]
    ids_validos = {c["id"] for c in chunks}
    dados = [json.loads(l) for l in open(RAIZ / "dados/dataset.jsonl", encoding="utf-8") if l.strip()]
    orig = [d for d in dados if d["respondivel"] and d.get("origem", "original") == "original"]
    trechos = "\n\n".join(f"[{c['id']}]\n{c['texto']}" for c in chunks)
    import anthropic
    cli = anthropic.Anthropic()
    saida, sem = [], 0
    for s in range(0, len(orig), 15):
        lote = orig[s:s + 15]
        lista = "\n".join(f"{i}. Pergunta: {q['pergunta']}\n   Gabarito: {q['gabarito']}" for i, q in enumerate(lote))
        res = {r["i"]: r.get("trechos", []) for r in chamar_json(cli, PROMPT.format(trechos=trechos, lista=lista))}
        for i, q in enumerate(lote):
            exc = [x for x in res.get(i, []) if x in ids_validos]
            if not exc:
                sem += 1
                continue
            saida.append({"id": f"ind_{q['id']}", "pergunta": q["pergunta"],
                          "gabarito": "NÃO DISPONÍVEL NO CONTEXTO (trecho retirado da recuperação)",
                          "gabarito_original": q["gabarito"], "respondivel": False, "regime": "induzido",
                          "grupo": q.get("grupo", q["id"]), "fato": q.get("fato", ""), "excluir": exc})
        print(f"  {min(s + 15, len(orig))}/{len(orig)}")
    with open(RAIZ / "dados/dataset_induzido.jsonl", "w", encoding="utf-8") as f:
        for it in saida:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    n_exc = [len(x["excluir"]) for x in saida]
    print(f"OK: {len(saida)} perguntas no regime induzido ({sem} sem trecho identificado, descartadas).")
    print(f"Trechos retirados por pergunta: mín {min(n_exc)}, máx {max(n_exc)}, média {sum(n_exc)/len(n_exc):.1f} (de {len(chunks)}).")


if __name__ == "__main__":
    main()
