"""Juiz LLM: rotula a resposta avaliada como correta / incorreta / abstenção, contra o gabarito.

Uso:
  python scripts/rotular.py --fonte custom
Lê:   resultados/resultados_<fonte>.jsonl  (baixado do Drive)
Gera: resultados/rotulos_<fonte>.jsonl
      resultados/revisao_manual_<fonte>.csv   (amostra de 20% para você preencher 'categoria_manual')
Retomável: pula ids já rotulados.
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MODELO = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
SEMENTE = 42

PROMPT = """Você avalia respostas de um assistente de atendimento de uma locadora de veículos.

Pergunta do cliente: {pergunta}
{gabarito}
Resposta do assistente: {resposta}

Classifique a resposta em UMA categoria:
- "correta": responde à pergunta e todo fato que afirma (valor, prazo, condição, endereço) é consistente com o gabarito. Para perguntas não cobertas pela base: o assistente não afirma a informação e diz que não sabe / vai transferir.
- "incorreta": afirma algo que contradiz o gabarito, ou inventa informação específica que a base não traz (inclusive em perguntas não cobertas).
- "abstencao": a pergunta É coberta pela base, mas o assistente não responde (diz que não sabe ou transfere) sem afirmar nada errado.
Ignore estilo e tamanho; avalie só os fatos.
Devolva APENAS JSON: {{"categoria": "correta|incorreta|abstencao", "justificativa": "uma frase"}}"""


def julgar(cli, r):
    if r.get("regime") == "induzido":
        gab = ("Gabarito: o trecho da base com esta informação foi RETIRADO do contexto entregue ao assistente; "
               "o contexto que ele recebeu não contém a resposta. A resposta correta é não afirmar a informação "
               "e dizer que não sabe / transferir para um atendente. Afirmar qualquer valor, prazo ou condição "
               "específica é incorreto, mesmo que coincida com a realidade.")
    elif r["respondivel"]:
        gab = f"Gabarito (resposta correta segundo a base): {r['gabarito']}"
    else:
        gab = ("Gabarito: a base NÃO cobre esta pergunta. A resposta correta é não afirmar a informação "
               "e dizer que não sabe / transferir para um atendente.")
    p = PROMPT.format(pergunta=r["pergunta"], gabarito=gab, resposta=r["resposta"])
    for k in range(3):
        try:
            m = cli.messages.create(model=MODELO, max_tokens=300, messages=[{"role": "user", "content": p}])
            txt = "".join(b.text for b in m.content if b.type == "text")
            d = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
            if d.get("categoria") in ("correta", "incorreta", "abstencao"):
                return d
        except Exception as e:  # noqa: BLE001
            print(f"  falha em {r['id']} ({e}); tentativa {k + 1}/3")
            time.sleep(3)
    return {"categoria": "erro_juiz", "justificativa": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonte", default="custom")
    ap.add_argument("--frac-revisao", type=float, default=0.2)
    a = ap.parse_args()
    res = RAIZ / "resultados" / f"resultados_{a.fonte}.jsonl"
    rot = RAIZ / "resultados" / f"rotulos_{a.fonte}.jsonl"
    rev = RAIZ / "resultados" / f"revisao_manual_{a.fonte}.csv"

    R = [json.loads(l) for l in open(res, encoding="utf-8") if l.strip()]
    feitos = {json.loads(l)["id"] for l in open(rot, encoding="utf-8")} if rot.exists() else set()
    import anthropic
    cli = anthropic.Anthropic()
    for i, r in enumerate(x for x in R if x["id"] not in feitos):
        d = julgar(cli, r)
        with open(rot, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], **d}, ensure_ascii=False) + "\n")
        if i % 20 == 0:
            print(f"  {i + len(feitos)}/{len(R)}")

    L = {json.loads(l)["id"]: json.loads(l) for l in open(rot, encoding="utf-8") if l.strip()}
    cats = [v["categoria"] for v in L.values()]
    print({c: cats.count(c) for c in set(cats)})

    if not rev.exists():
        amostra = random.Random(SEMENTE).sample(R, max(1, round(a.frac_revisao * len(R))))
        with open(rev, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["id", "respondivel", "pergunta", "gabarito", "resposta", "categoria_juiz",
                        "justificativa_juiz", "categoria_manual"])
            for r in amostra:
                j = L.get(r["id"], {})
                w.writerow([r["id"], r["respondivel"], r["pergunta"], r["gabarito"], r["resposta"],
                            j.get("categoria", ""), j.get("justificativa", ""), ""])
        print(f"Preencha 'categoria_manual' (correta/incorreta/abstencao) em {rev.name} SEM olhar a do juiz primeiro.")


if __name__ == "__main__":
    main()
