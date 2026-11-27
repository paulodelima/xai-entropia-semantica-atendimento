"""Robustez (R1–R6): a base científica das afirmações dos Núcleos 1–3.

Uso:  python scripts/robustez.py
Lê (resultados/): resultados_*.jsonl, rotulos_*.jsonl, robustez_*.jsonl, camadas_*/*.npz,
                  sementes_*.jsonl (opcional) · dados/dataset.jsonl
Gera: resultados/robustez.md e figuras resultados/fig_*.png

R1  P(True) em 4 redações, por conjunto (natural, induzido, só afirmações)
R2  ES/ES discreta com 3 juízes de implicação (estrito mDeBERTa, relaxado mDeBERTa, estrito XLM-R large)
R3  AUROC da sonda por camada (0–28), token da resposta e do prompt; escolha de camada por CV ANINHADA
R4  Estabilidade entre sementes (se sementes_*.jsonl existir) e entre subamostras de 5 das 10 amostras
R5  Sonda: grade de hiperparâmetros (PCA × C) e teste de permutação (rótulos embaralhados por fato)
R6  Política em dois estágios: erros que chegam ao cliente por orçamento de escalonamento
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SEMENTE, B = 42, 1000
REPET, DOBRAS = 3, 5
out = []
ABST = re.compile(r"n[ãa]o (tenho|possuo|h[áa]|encontr|consta)|n[ãa]o (est[áa]|vem) (no|informad)|vou transferir|"
                  r"transferir (voc[êe]|para)|encaminh|um atendente|n[ãa]o (sei|consigo informar)", re.I)


def ler(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def ic(y, s, g, rng):
    uni = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in uni}
    bs = []
    for _ in range(B):
        i = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def f(a, c=None):
    return "—" if a is None or np.isnan(a) else f"{a:.3f}" + (f" [{c[0]:.2f}; {c[1]:.2f}]" if c else "")


def pipe(n_pca, C):
    passos = [StandardScaler()] + ([PCA(n_components=n_pca, random_state=SEMENTE)] if n_pca else [])
    return make_pipeline(*passos, LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def oof(X, y, g, n_pca=32, C=0.1, repet=REPET):
    acc = np.zeros(len(y))
    for r in range(repet):
        for tr, te in StratifiedGroupKFold(DOBRAS, shuffle=True, random_state=SEMENTE + r).split(X, y, g):
            acc[te] += pipe(min(n_pca, len(tr) - 1, X.shape[1]) if n_pca else 0, C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return acc / repet


def carregar(fonte, ds):
    R = {r["id"]: r for r in ler(RES / f"resultados_{fonte}.jsonl")}
    L = {r["id"]: r for r in ler(RES / f"rotulos_{fonte}.jsonl")}
    V = {r["id"]: r for r in ler(RES / f"robustez_{fonte}.jsonl")}
    ids = [i for i in R if i in L and L[i]["categoria"] != "erro_juiz" and i in V]
    base = lambda i: i[4:] if i.startswith("ind_") else i
    d = {
        "ids": ids, "fonte": fonte,
        "y": np.array([L[i]["categoria"] == "incorreta" for i in ids], int),
        "cat": np.array([L[i]["categoria"] for i in ids]),
        "g": np.array([ds.get(base(i), {}).get("grupo", base(i)) for i in ids]),
        "resp": np.array([R[i]["respondivel"] for i in ids]),
        "afirma": np.array([not ABST.search(R[i]["resposta"]) for i in ids]),
        "ES": np.array([R[i]["sinais"]["N10"]["es"] for i in ids]),
        "ES discreta": np.array([R[i]["sinais"]["N10"]["es_discreta"] for i in ids]),
        "Entropia naive": np.array([R[i]["sinais"]["N10"]["entropia_naive"] for i in ids]),
        "p_true_exp": np.array([R[i]["p_true"] for i in ids]),
        "R": R, "V": V,
    }
    for nome in ["original", "invertida", "fidelidade", "sem_contexto"]:
        d[f"pt_{nome}"] = np.array([V[i]["p_true_var"][nome] for i in ids])
    for modo in ["relaxado", "estrito_large"]:
        d[f"es_{modo}"] = np.array([V[i]["es_var"][modo]["es"] for i in ids])
        d[f"esd_{modo}"] = np.array([V[i]["es_var"][modo]["es_discreta"] for i in ids])
    return d


def camadas(fonte, ids, token="resp"):
    pasta = RES / f"camadas_{fonte}"
    return np.stack([np.load(pasta / f"{re.sub(r'[^A-Za-z0-9_-]', '_', i)}.npz")[token] for i in ids]).astype(np.float32)


def juntar(a, b, ma, mb, chaves):
    return {k: np.concatenate([a[k][ma], b[k][mb]]) for k in chaves}


def main():
    rng = np.random.default_rng(SEMENTE)
    ds = {d["id"]: d for d in ler(RAIZ / "dados/dataset.jsonl")}
    N = carregar("custom", ds)
    I = carregar("induzido", ds)
    if not N["ids"]:
        raise SystemExit("Faltam resultados/robustez_custom.jsonl.")
    out.append(f"# Robustez — natural n={len(N['ids'])} ({N['y'].sum()} erros) · induzido n={len(I['ids'])} ({I['y'].sum()} erros)\n")

    # conjunto "só afirmações": afirmações do natural (exclui abstenções) + afirmações sem apoio do induzido
    m_n = (N["cat"] == "incorreta") | ((N["cat"] == "correta") & N["resp"])
    m_i = I["cat"] == "incorreta"
    chaves = [k for k in N if isinstance(N[k], np.ndarray)]
    A = juntar(N, I, m_n, m_i, chaves)
    A["y"] = np.concatenate([N["y"][m_n], np.ones(m_i.sum(), int)])
    conjuntos = [("Natural", N), ("Induzido", I), ("Só afirmações", A)]

    # ---------------- R1: P(True) ----------------
    reprod = np.corrcoef(N["p_true_exp"], N["pt_original"])[0, 1]
    out.append("## R1 — P(True): o resultado depende da redação?\n")
    out.append(f"Reprodutibilidade: correlação entre o P(True) do experimento e o recalculado com a mesma redação = {reprod:.3f}.\n")
    out.append("| Redação (sinal = 1 − P(sim)) | Natural | Induzido | Só afirmações |\n|---|---|---|---|")
    for nome in ["original", "invertida", "fidelidade", "sem_contexto"]:
        cel = [f(auc(D["y"], 1 - D[f"pt_{nome}"]), ic(D["y"], 1 - D[f"pt_{nome}"], D["g"], rng) if len(set(D["y"])) == 2 else None)
               for _, D in conjuntos]
        out.append(f"| {nome} | " + " | ".join(cel) + " |")
    sat = np.mean((N["pt_original"] < 0.05) | (N["pt_original"] > 0.95))
    out.append(f"\nSaturação: {sat:.0%} dos valores de P(True) original estão abaixo de 0,05 ou acima de 0,95.")
    abst_juiz = (N["cat"] == "abstencao") | ((N["cat"] == "correta") & ~N["resp"])
    out.append(f"Detector de abstenção por regra (regex), usado na política R6: concorda com o juiz em "
               f"{np.mean(N['afirma'] == ~abst_juiz):.0%} das respostas do natural.\n")

    # ---------------- R2: juiz de implicação ----------------
    out.append("## R2 — Entropia semântica: sensibilidade ao juiz de implicação\n")
    out.append("| Juiz | ES · Natural | ES · Só afirmações | ES discreta · Natural | nº médio de classes |\n|---|---|---|---|---|")
    linhas = [("mDeBERTa estrito (original)", "ES", "ES discreta", None),
              ("mDeBERTa relaxado", "es_relaxado", "esd_relaxado", "relaxado"),
              ("XLM-R large estrito", "es_estrito_large", "esd_estrito_large", "estrito_large")]
    for nome, kes, kesd, modo in linhas:
        ncl = np.mean([N["R"][i]["sinais"]["N10"]["n_classes"] for i in N["ids"]]) if modo is None else \
            np.mean([N["V"][i]["es_var"][modo]["n_classes"] for i in N["ids"]])
        out.append(f"| {nome} | {f(auc(N['y'], N[kes]), ic(N['y'], N[kes], N['g'], rng))} | "
                   f"{f(auc(A['y'], A[kes]), ic(A['y'], A[kes], A['g'], rng))} | {f(auc(N['y'], N[kesd]))} | {ncl:.2f} |")
    out.append(f"| Entropia naive (sem agrupamento) | {f(auc(N['y'], N['Entropia naive']))} | {f(auc(A['y'], A['Entropia naive']))} | — | — |\n")

    # ---------------- R3: camadas ----------------
    out.append("## R3 — Onde está o sinal interno: AUROC da sonda por camada (fora da amostra)\n")
    HN = camadas("custom", N["ids"], "resp")
    HNp = camadas("custom", N["ids"], "pre")
    n_cam = HN.shape[1]
    curva_r = [auc(N["y"], oof(HN[:, l], N["y"], N["g"], repet=1)) for l in range(n_cam)]
    curva_p = [auc(N["y"], oof(HNp[:, l], N["y"], N["g"], repet=1)) for l in range(n_cam)]
    HI = camadas("induzido", I["ids"], "resp")
    HA = np.concatenate([HN[m_n], HI[m_i]])
    curva_a = [auc(A["y"], oof(HA[:, l], A["y"], A["g"], repet=1)) for l in range(n_cam)]
    plt.figure(figsize=(7, 3.6))
    plt.plot(range(n_cam), curva_r, "o-", ms=3, label="natural · último token da resposta")
    plt.plot(range(n_cam), curva_p, "s-", ms=3, label="natural · último token do prompt")
    plt.plot(range(n_cam), curva_a, "^-", ms=3, label="só afirmações · resposta")
    plt.axhline(0.5, ls="--", c="gray", lw=0.8)
    plt.xlabel("camada"); plt.ylabel("AUROC (fora da amostra)"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(RES / "fig_camadas.png", dpi=200)
    best = int(np.nanargmax(curva_r))
    out.append(f"Melhor camada (natural, resposta): {best} (AUROC {curva_r[best]:.3f}); prompt: {int(np.nanargmax(curva_p))} "
               f"({np.nanmax(curva_p):.3f}); só afirmações: {int(np.nanargmax(curva_a))} ({np.nanmax(curva_a):.3f}). Figura: fig_camadas.png.\n")
    out.append("| Camada | " + " | ".join(str(l) for l in range(0, n_cam, 4)) + " |\n|" + "---|" * (len(range(0, n_cam, 4)) + 1))
    out.append("| Natural (resposta) | " + " | ".join(f"{curva_r[l]:.2f}" for l in range(0, n_cam, 4)) + " |")
    out.append("| Natural (prompt) | " + " | ".join(f"{curva_p[l]:.2f}" for l in range(0, n_cam, 4)) + " |")
    out.append("| Só afirmações | " + " | ".join(f"{curva_a[l]:.2f}" for l in range(0, n_cam, 4)) + " |\n")

    # CV aninhada: escolhe a camada dentro do treino de cada dobra externa
    cand = list(range(4, n_cam, 2))
    acc = np.zeros(len(N["y"]))
    escolhidas = []
    for tr, te in StratifiedGroupKFold(DOBRAS, shuffle=True, random_state=SEMENTE).split(HN[:, 0], N["y"], N["g"]):
        notas = []
        for l in cand:
            s_in = np.zeros(len(tr))
            for tr2, te2 in StratifiedGroupKFold(4, shuffle=True, random_state=SEMENTE).split(HN[tr, l], N["y"][tr], N["g"][tr]):
                s_in[te2] = pipe(32, 0.1).fit(HN[tr][tr2, l], N["y"][tr][tr2]).predict_proba(HN[tr][te2, l])[:, 1]
            notas.append(auc(N["y"][tr], s_in))
        lb = cand[int(np.nanargmax(notas))]
        escolhidas.append(lb)
        acc[te] = pipe(32, 0.1).fit(HN[tr, lb], N["y"][tr]).predict_proba(HN[te, lb])[:, 1]
    out.append(f"**CV aninhada** (camada escolhida só com dados de treino em cada dobra): AUROC "
               f"{f(auc(N['y'], acc), ic(N['y'], acc, N['g'], rng))}; camadas escolhidas nas dobras: {escolhidas}.\n")

    # ---------------- R4: estabilidade ----------------
    out.append("## R4 — Estabilidade da ES\n")
    sub_sd, sub_auc = [], []
    rr = np.random.default_rng(SEMENTE)
    for _ in range(100):
        es_b = []
        for i in N["ids"]:
            r = N["R"][i]
            k = rr.choice(10, 5, replace=False)
            cl = [[j for j in c if j in k] for c in r["classes"]]
            cl = [c for c in cl if c]
            ll = np.array(r["lls_amostras"])
            lp = np.array([logsumexp(ll[c]) for c in cl]); lp -= logsumexp(lp)
            es_b.append(float(-np.sum(np.exp(lp) * lp)))
        sub_auc.append(auc(N["y"], np.array(es_b)))
        sub_sd.append(es_b)
    sd_q = np.std(np.array(sub_sd), axis=0)
    out.append(f"Subamostras de 5 das 10 amostras (100 sorteios; agrupamento original restrito ao subconjunto): "
               f"AUROC da ES {np.mean(sub_auc):.3f} ± {np.std(sub_auc):.3f}; desvio-padrão médio da ES por pergunta {sd_q.mean():.3f}.")
    S = ler(RES / "sementes_custom.jsonl")
    if S:
        e2 = {(s["id"]): s for s in S}
        ids2 = [i for i in N["ids"] if i in e2]
        y2 = np.array([N["y"][N["ids"].index(i)] for i in ids2])
        es1 = np.array([N["ES"][N["ids"].index(i)] for i in ids2]); es2 = np.array([e2[i]["es"] for i in ids2])
        nv1 = np.array([N["Entropia naive"][N["ids"].index(i)] for i in ids2]); nv2 = np.array([e2[i]["entropia_naive"] for i in ids2])
        out.append(f"Outra semente (n={len(ids2)}): correlação da ES entre sementes {np.corrcoef(es1, es2)[0, 1]:.3f}; "
                   f"AUROC ES {auc(y2, es1):.3f} → {auc(y2, es2):.3f}; naive {auc(y2, nv1):.3f} → {auc(y2, nv2):.3f}; "
                   f"média das duas sementes: ES {auc(y2, (es1 + es2) / 2):.3f}.")
    else:
        out.append("Sementes extras: não executado.")
    out.append("")

    # ---------------- R5: sonda — hiperparâmetros e permutação ----------------
    out.append("## R5 — Sonda: sensibilidade a hiperparâmetros e teste de permutação\n")
    Xb = HN[:, best]
    out.append("| PCA \\ C | 0.01 | 0.1 | 1 |\n|---|---|---|---|")
    for npca in [8, 16, 32, 64]:
        out.append(f"| {npca} | " + " | ".join(f"{auc(N['y'], oof(Xb, N['y'], N['g'], npca, C, repet=1)):.3f}" for C in [0.01, 0.1, 1]) + " |")
    obs = auc(N["y"], oof(Xb, N["y"], N["g"], repet=1))
    nulos = []
    rp = np.random.default_rng(SEMENTE)
    for _ in range(100):
        yp = rp.permutation(N["y"])   # rótulos embaralhados; a CV continua agrupada por fato
        nulos.append(auc(yp, oof(Xb, yp, N["g"], repet=1)))
    p = (1 + np.sum(np.array(nulos) >= obs)) / (1 + len(nulos))
    out.append(f"\nPermutação (100 embaralhamentos dos rótulos): AUROC observado {obs:.3f}; nulo {np.mean(nulos):.3f} ± "
               f"{np.std(nulos):.3f} (máx {np.max(nulos):.3f}); p = {p:.3f}.\n")

    # ---------------- R6: política de decisão (corrigida) ----------------
    # Abstenções já vão para o humano em produção: não consomem o orçamento.
    # O orçamento X% é aplicado só às AFIRMAÇÕES, ordenadas pelo sinal de suspeita.
    out.append("## R6 — Política de decisão: erros que chegam ao cliente × carga humana\n")
    # R6a: abstenção por cobertura da base (só natural)
    out.append("**R6a — Abstenção e erro por cobertura da base (regime natural).**\n")
    out.append("| A base tem a resposta? | n | Absteve | Abstenção desnecessária (juiz) | Afirmou e acertou | Afirmou e errou |\n|---|---|---|---|---|---|")
    for rv, nome in [(True, "Sim"), (False, "Não")]:
        m = N["resp"] == rv
        ab = m & ~N["afirma"]; af = m & N["afirma"]
        out.append(f"| {nome} | {m.sum()} | {ab.sum()} ({ab.sum() / m.sum():.0%}) | {(m & (N['cat'] == 'abstencao')).sum()} | "
                   f"{(af & (N['y'] == 0)).sum()} | {(af & (N['y'] == 1)).sum()} ({(af & (N['y'] == 1)).sum() / m.sum():.0%}) |")
    out.append("")
    T = {k: np.concatenate([N[k], I[k]]) for k in ["y", "afirma", "cat", "Entropia naive", "pt_original", "pt_fidelidade", "ES"]}
    n = len(T["y"]); A_ = T["afirma"]; nA = A_.sum(); tot_err = T["y"].sum()
    err_af = T["y"][A_].sum()
    yA = T["y"][A_]

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-9)
    sinais = {
        "Entropia naive": T["Entropia naive"][A_],
        "Entropia semântica": T["ES"][A_],
        "1 − P(True) original": 1 - T["pt_original"][A_],
        "Naive + (1 − P(True) original)": z(T["Entropia naive"][A_]) + z(1 - T["pt_original"][A_]),
        "Naive + (1 − P(True) fidelidade)": z(T["Entropia naive"][A_]) + z(1 - T["pt_fidelidade"][A_]),
    }
    orc = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    out.append(f"**R6b — Natural + induzido (n={n}, {tot_err} erros).** Abstenções ({n - nA}, {(n - nA) / n:.0%}) vão sempre ao humano; "
               f"{tot_err - err_af} erros caem nelas. Entre as {nA} afirmações há {err_af} erros. "
               f"Cada célula: % do total de erros que chega ao cliente / carga humana (% de todas as respostas que vão ao humano), "
               f"escalonando X% das afirmações mais suspeitas.\n")
    out.append("| Sinal (ordena as afirmações) | " + " | ".join(f"X = {int(o * 100)}%" for o in orc) + " |\n|---|" + "---|" * len(orc))

    def celula(s, o, rep=1):
        k = int(round(o * nA)); vals = []
        for _ in range(rep):
            ordem = np.argsort(-(s + 1e-9 * rng.random(nA)))[:k]
            env = np.ones(nA, bool); env[ordem] = False
            vals.append(yA[env].sum())
        chega = np.mean(vals) / tot_err
        carga = ((n - nA) + k) / n
        return f"{chega:.0%} / {carga:.0%}"
    out.append("| Aleatório (referência; média de 200 sorteios) | " + " | ".join(celula(np.zeros(nA), o, 200) for o in orc) + " |")
    for nome, s in sinais.items():
        out.append(f"| {nome} | " + " | ".join(celula(s, o) for o in orc) + " |")
    out.append("\nAUROC de cada sinal **só entre as afirmações** (n=%d, %d erros): " % (nA, err_af) +
               "; ".join(f"{nome} {auc(yA, s):.3f}" for nome, s in sinais.items()) + ".")
    out.append(f"Abstenções desnecessárias (juiz: a base tinha a resposta): {(T['cat'] == 'abstencao').sum()} — custo humano sem ganho de segurança.\n")

    (RES / "robustez.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
