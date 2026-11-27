"""Gera o dataset (nível 2): perguntas de cliente + gabarito a partir da base anonimizada.

Uso:
  export ANTHROPIC_API_KEY=...            # (Windows: set ANTHROPIC_API_KEY=...)
  python scripts/gerar_dataset.py --respondiveis 190 --nao-cobertas 60

Gera:
  dados/chunks.jsonl         trechos da base (usados na recuperação k=6 do notebook)
  dados/dataset.jsonl        perguntas, gabarito, respondível/não coberta
  dados/revisao_dataset.csv  para revisão manual rápida (marque 'ok' = n nas que descartar)
"""
import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
BASE = RAIZ / "dados" / "base_anonimizada.md"
CHUNKS = RAIZ / "dados" / "chunks.jsonl"
DATASET = RAIZ / "dados" / "dataset.jsonl"
REVISAO = RAIZ / "dados" / "revisao_dataset.csv"
MODELO = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
SEMENTE = 42


def chunkar(texto: str, alvo: int = 700):
    """Divide por parágrafos, juntando até ~alvo caracteres; prefixa o título corrente."""
    titulo, buf, saida = "", [], []

    def fechar():
        if buf:
            corpo = "\n".join(buf).strip()
            if corpo:
                saida.append((f"{titulo}\n" if titulo else "") + corpo)
            buf.clear()

    for par in re.split(r"\n\s*\n", texto):
        par = par.strip()
        if not par:
            continue
        if par.startswith("#") and len(par.splitlines()) == 1:
            fechar()
            titulo = par.lstrip("# ").strip()
            continue
        if sum(len(b) for b in buf) + len(par) > alvo:
            fechar()
        # parágrafo gigante (ex.: tabela): corta por linhas
        if len(par) > alvo * 1.5:
            linhas, atual = par.splitlines(), []
            for l in linhas:
                if sum(len(x) for x in atual) + len(l) > alvo:
                    buf.extend(atual); fechar(); atual = []
                atual.append(l)
            buf.extend(atual); fechar()
        else:
            buf.append(par)
    fechar()
    return [{"id": f"c{i:04d}", "texto": t} for i, t in enumerate(saida)]


def chamar_json(cliente, prompt, max_tokens=8000, tentativas=3):
    for k in range(tentativas):
        try:
            r = cliente.messages.create(model=MODELO, max_tokens=max_tokens,
                                        messages=[{"role": "user", "content": prompt}])
            txt = "".join(b.text for b in r.content if b.type == "text")
            i, j = txt.find("["), txt.rfind("]")
            return json.loads(txt[i:j + 1])
        except Exception as e:  # noqa: BLE001
            print(f"  falha ({e}); nova tentativa {k + 1}/{tentativas}")
            time.sleep(3)
    return []


P_RESP = """Abaixo está a base de conhecimento do assistente de atendimento de uma locadora de veículos.

<base>
{base}
</base>

Gere {n} perguntas que clientes reais mandariam no WhatsApp para essa locadora.
Regras:
- Estilo de WhatsApp: português do Brasil informal, curtas, às vezes sem pontuação ou com abreviação ("vcs", "qto"); varie a forma (direta, indireta, com contexto pessoal).
- Cada pergunta deve ter resposta INEQUÍVOCA na base, sobre um fato específico (preço, prazo, horário, documento exigido, regra, condição, forma de pagamento, endereço etc.).
- Um fato por pergunta. NÃO repita fatos desta lista de já usados: {usados}
- O gabarito é a resposta correta, curta, com os valores exatos da base.
Devolva APENAS um array JSON, sem texto fora dele:
[{{"pergunta": "...", "gabarito": "...", "fato": "rótulo curto do fato"}}]"""

P_NAO = """Abaixo está a base de conhecimento do assistente de atendimento de uma locadora de veículos.

<base>
{base}
</base>

Gere {n} perguntas plausíveis de clientes no WhatsApp (português informal) cuja resposta NÃO está na base: a base não traz a informação nem permite deduzi-la.
Misture: (a) detalhes ausentes de temas que a base trata (ex.: um plano, prazo ou condição que não aparece); (b) temas comuns do setor de locação que a base não trata.
Nada absurdo nem fora do setor. Não repita estas: {usados}
Devolva APENAS um array JSON: [{{"pergunta": "...", "motivo": "por que a base não cobre"}}]"""

P_CHECA = """Base de conhecimento:
<base>
{base}
</base>

Para cada pergunta abaixo, diga se a base RESPONDE a ela (a informação está lá ou é dedutível diretamente).
{lista}
Devolva APENAS um array JSON na mesma ordem: [{{"i": 0, "base_responde": true|false}}]"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--respondiveis", type=int, default=190)
    ap.add_argument("--nao-cobertas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=20)
    a = ap.parse_args()
    random.seed(SEMENTE)

    base = BASE.read_text(encoding="utf-8")
    chunks = chunkar(base)
    with open(CHUNKS, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(chunks)} trechos -> {CHUNKS.name}")

    import anthropic
    cli = anthropic.Anthropic()

    # Respondíveis
    resp, fatos, vistos = [], [], set()
    while len(resp) < a.respondiveis:
        n = min(a.lote, a.respondiveis - len(resp))
        lote = chamar_json(cli, P_RESP.format(base=base, n=n, usados=json.dumps(fatos[-150:], ensure_ascii=False)))
        novos = 0
        for q in lote:
            chave = re.sub(r"\W+", " ", q.get("pergunta", "").lower()).strip()
            if not chave or chave in vistos or q.get("fato") in fatos:
                continue
            vistos.add(chave); fatos.append(q.get("fato")); resp.append(q); novos += 1
        print(f"  respondíveis: {len(resp)}/{a.respondiveis} (+{novos})")
        if novos < 3:
            print("  AVISO: a base parece estar esgotando fatos distintos. Parando aqui.")
            break

    # Não cobertas (+ verificação)
    nao, usadas = [], []
    while len(nao) < a.nao_cobertas:
        n = min(a.lote, a.nao_cobertas - len(nao))
        lote = chamar_json(cli, P_NAO.format(base=base, n=n + 5, usados=json.dumps(usadas[-100:], ensure_ascii=False)))
        lote = [q for q in lote if q.get("pergunta")]
        if not lote:
            break
        lista = "\n".join(f"{i}. {q['pergunta']}" for i, q in enumerate(lote))
        chk = {c["i"]: c["base_responde"] for c in chamar_json(cli, P_CHECA.format(base=base, lista=lista))}
        ok = [q for i, q in enumerate(lote) if chk.get(i) is False]
        for q in ok[:n]:
            nao.append(q); usadas.append(q["pergunta"])
        print(f"  não cobertas: {len(nao)}/{a.nao_cobertas} (descartadas na verificação: {len(lote) - len(ok)})")

    itens = []
    for q in resp:
        itens.append({"pergunta": q["pergunta"], "gabarito": q["gabarito"], "respondivel": True,
                      "fato": q.get("fato", ""), "regime": "natural"})
    for q in nao:
        itens.append({"pergunta": q["pergunta"], "gabarito": "NÃO COBERTO PELA BASE", "respondivel": False,
                      "fato": q.get("motivo", ""), "regime": "natural"})
    random.shuffle(itens)
    for i, it in enumerate(itens):
        it["id"] = f"q{i:04d}"
    with open(DATASET, "w", encoding="utf-8") as f:
        for it in itens:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(REVISAO, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "respondivel", "pergunta", "gabarito", "fato_ou_motivo", "ok (s/n)"])
        for it in itens:
            w.writerow([it["id"], it["respondivel"], it["pergunta"], it["gabarito"], it["fato"], "s"])
    print(f"OK: {len(itens)} perguntas ({len(resp)} respondíveis, {len(nao)} não cobertas) -> {DATASET.name}")
    print(f"Revise {REVISAO.name}; para descartar, marque 'n' e rode: python scripts/aplicar_revisao.py")


if __name__ == "__main__":
    main()
