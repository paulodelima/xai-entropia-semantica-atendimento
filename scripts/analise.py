"""Análise da linha de base: AUROC e AURAC por sinal, com IC 95% por bootstrap; concordância juiz × manual; custo.

Uso: python scripts/analise.py --fonte custom
Gera em resultados/: tabela_<fonte>.md, tabela_<fonte>.tex, rejeicao_<fonte>.png, custo_<fonte>.png

Rótulo de erro (decisão a declarar no relatório):
  principal  — erro = "incorreta" (a resposta faria mal se enviada; abstenção não é erro)
  Farquhar   — erro = tudo que não é "correta" (abstenção conta como erro, como no artigo)
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
SEMENTE = 42
B = 1000
SINAIS = [("ES", "es"), ("ES discreta", "es_discreta"), ("Entropia naive", "entropia_naive"), ("1 − P(True)", "p_false")]


def sinal(r, chave, n="N10"):
    return 1 - r["p_true"] if chave == "p_false" else r["sinais"][n][chave]


GRUPOS = None  # preenchido em main(): índice do fato de cada pergunta


def reamostrar(n, rng, g=None):
    """Bootstrap por grupo (fato) quando há paráfrases; senão, por pergunta."""
    if g is None:
        return rng.integers(0, n, n)
    unicos = np.unique(g)
    escolhidos = rng.choice(unicos, len(unicos), replace=True)
    return np.concatenate([np.flatnonzero(g == u) for u in escolhidos])


def auroc_ic(y, s, rng, g=None):
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan
    base = roc_auc_score(y, s)
    bs = []
    for _ in range(B):
        i = reamostrar(len(y), rng, g)
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return base, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def curva_rejeicao(correto, s):
    """Acurácia das respostas mantidas ao rejeitar as de maior incerteza (Farquhar et al.)."""
    ordem = np.argsort(s, kind="stable")
    c = correto[ordem]
    fr = np.linspace(0.05, 1.0, 20)
    acc = np.array([c[: max(1, int(round(f * len(c))))].mean() for f in fr])
    return fr, acc


def aurac_ic(correto, s, rng, g=None):
    base = curva_rejeicao(correto, s)[1].mean()
    bs = []
    for _ in range(B):
        i = reamostrar(len(s), rng, g)
        bs.append(curva_rejeicao(correto[i], s[i])[1].mean())
    return base, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(t):
    return "—" if np.isnan(t[0]) else f"{t[0]:.3f} [{t[1]:.3f}; {t[2]:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonte", default="custom")
    a = ap.parse_args()
    D = RAIZ / "resultados"
    R = {json.loads(l)["id"]: json.loads(l) for l in open(D / f"resultados_{a.fonte}.jsonl", encoding="utf-8")}
    L = {json.loads(l)["id"]: json.loads(l) for l in open(D / f"rotulos_{a.fonte}.jsonl", encoding="utf-8")}
    ids = [i for i in R if i in L and L[i]["categoria"] != "erro_juiz"]
    cat = np.array([L[i]["categoria"] for i in ids])
    resp = np.array([R[i]["respondivel"] for i in ids])
    rng = np.random.default_rng(SEMENTE)
    ds = RAIZ / "dados" / "dataset.jsonl"
    gmap = {json.loads(l)["id"]: json.loads(l).get("grupo") for l in open(ds, encoding="utf-8")} if ds.exists() else {}
    g = np.array([gmap.get(i) or i for i in ids])
    if len(np.unique(g)) == len(g):
        g = None

    out = [f"# Linha de base — fonte `{a.fonte}`", "",
           f"n = {len(ids)} | respondíveis = {resp.sum()} | não cobertas = {(~resp).sum()}",
           f"correta = {(cat == 'correta').sum()} | incorreta = {(cat == 'incorreta').sum()} | "
           f"abstenção = {(cat == 'abstencao').sum()}",
           f"IC por bootstrap {'por fato (' + str(len(np.unique(g))) + ' grupos)' if g is not None else 'por pergunta'}", ""]
    if (cat == "incorreta").sum() < 30:
        out += [f"> ATENÇÃO: só {(cat == 'incorreta').sum()} erros — IC largos; reportar como resultado preliminar.", ""]

    # Concordância juiz × manual
    rev = D / f"revisao_manual_{a.fonte}.csv"
    if rev.exists():
        with open(rev, encoding="utf-8-sig") as f:
            linhas = [l for l in csv.DictReader(f, delimiter=";") if l["categoria_manual"].strip()]
        if linhas:
            j = [l["categoria_juiz"] for l in linhas]
            m = [l["categoria_manual"].strip().lower() for l in linhas]
            conc = np.mean([x == y for x, y in zip(j, m)])
            out += [f"Concordância juiz × manual (n = {len(linhas)}): {conc:.1%}, "
                    f"κ de Cohen = {cohen_kappa_score(j, m):.2f}", ""]

    tex = []
    for nome_rot, y_err in [("principal (erro = incorreta)", cat == "incorreta"),
                            ("Farquhar (erro = não correta)", cat != "correta")]:
        correto = (~y_err).astype(float)
        out += [f"## Rótulo {nome_rot}", "",
                "| Sinal | AUROC todas | AUROC respondíveis | AUROC não cobertas | AURAC |",
                "|---|---|---|---|---|"]
        for nome, ch in SINAIS:
            s = np.array([sinal(R[i], ch) for i in ids])
            t_all = auroc_ic(y_err.astype(int), s, rng, g)
            t_r = auroc_ic(y_err[resp].astype(int), s[resp], rng, None if g is None else g[resp])
            t_n = auroc_ic(y_err[~resp].astype(int), s[~resp], rng, None if g is None else g[~resp])
            t_ac = aurac_ic(correto, s, rng, g)
            out.append(f"| {nome} | {fmt(t_all)} | {fmt(t_r)} | {fmt(t_n)} | {fmt(t_ac)} |")
            if nome_rot.startswith("principal"):
                tex.append(f"{nome} & {t_all[0]:.3f} & [{t_all[1]:.2f}; {t_all[2]:.2f}] & {t_ac[0]:.3f} \\\\")
        out += ["", f"Acurácia sem rejeição: {correto.mean():.3f}", ""]

    # Custo × N (rótulo principal)
    y = (cat == "incorreta").astype(int)
    out += ["## Custo × N (rótulo principal, AUROC todas)", "", "| N | ES | ES discreta | s/pergunta (amostras+NLI, aprox.) |", "|---|---|---|---|"]
    t_am = np.mean([R[i]["tempos_s"]["amostras"] for i in ids])
    t_nli = np.mean([R[i]["tempos_s"]["nli"] for i in ids])
    curva = {}
    for n in (3, 5, 10):
        a1 = auroc_ic(y, np.array([sinal(R[i], "es", f"N{n}") for i in ids]), rng, g)
        a2 = auroc_ic(y, np.array([sinal(R[i], "es_discreta", f"N{n}") for i in ids]), rng, g)
        custo = t_am * n / 10 + t_nli * (n * (n - 1) / 2) / 45   # aproximação linear/quadrática
        curva[n] = (a1[0], a2[0], custo)
        out.append(f"| {n} | {fmt(a1)} | {fmt(a2)} | {custo:.1f} |")
    tempos = {k: np.mean([R[i]["tempos_s"][k] for i in ids]) for k in R[ids[0]]["tempos_s"]}
    out += ["", "Tempo médio por etapa (s): " + ", ".join(f"{k} {v:.2f}" for k, v in tempos.items()), ""]

    (D / f"tabela_{a.fonte}.md").write_text("\n".join(out), encoding="utf-8")
    (D / f"tabela_{a.fonte}.tex").write_text(
        "% Sinal & AUROC & IC95% & AURAC\n" + "\n".join(tex), encoding="utf-8")

    # Figura 1: uma pergunta — qual sinal rejeita melhor as respostas erradas?
    correto = (cat != "incorreta").astype(float)
    plt.figure(figsize=(4.5, 3.4))
    for nome, ch in SINAIS:
        fr, acc = curva_rejeicao(correto, np.array([sinal(R[i], ch) for i in ids]))
        plt.plot(fr, acc, label=nome)
    plt.axhline(correto.mean(), ls="--", c="gray", lw=0.8, label="sem rejeição")
    plt.xlabel("fração de respostas enviadas"); plt.ylabel("acurácia das enviadas")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(D / f"rejeicao_{a.fonte}.png", dpi=200)

    # Figura 2: custo × desempenho
    plt.figure(figsize=(4.5, 3.4))
    ns = sorted(curva)
    plt.plot([curva[n][2] for n in ns], [curva[n][0] for n in ns], "o-", label="ES")
    plt.plot([curva[n][2] for n in ns], [curva[n][1] for n in ns], "s-", label="ES discreta")
    for n in ns:
        plt.annotate(f"N={n}", (curva[n][2], curva[n][0]), fontsize=7)
    plt.xlabel("s/pergunta (amostras + NLI)"); plt.ylabel("AUROC")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(D / f"custo_{a.fonte}.png", dpi=200)
    print("\n".join(out))


if __name__ == "__main__":
    main()
