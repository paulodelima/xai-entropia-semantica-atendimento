"""Verificação conservadora do Núcleo 3: sonda e detector combinado com a camada
escolhida DENTRO do treino de cada dobra (CV aninhada), em vez de fixar resp_c14,
escolhida pelo AUROC fora da amostra entre 4 estados. Grava resultados/verifica_combinado.md."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import robustez as R

rng = np.random.default_rng(R.SEMENTE)
ds = {d["id"]: d for d in R.ler(R.RAIZ / "dados/dataset.jsonl")}
N = R.carregar("custom", ds)
y, g = N["y"], N["g"]
H = R.camadas("custom", N["ids"], "resp")              # (n, camadas, d)
escal = np.column_stack([N["ES"], N["ES discreta"], N["Entropia naive"], 1 - N["pt_original"]])
cand = list(range(4, H.shape[1], 2))
REP = 3

def comb_fit(tr, te, l):
    sc = StandardScaler().fit(escal[tr])
    hs = make_pipeline(StandardScaler(), PCA(n_components=8, random_state=R.SEMENTE)).fit(H[tr, l])
    Xtr = np.column_stack([sc.transform(escal[tr]), hs.transform(H[tr, l])])
    Xte = np.column_stack([sc.transform(escal[te]), hs.transform(H[te, l])])
    return LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]

def escolhe(tr):
    notas = []
    for l in cand:
        s = np.zeros(len(tr))
        for a, b in StratifiedGroupKFold(4, shuffle=True, random_state=R.SEMENTE).split(H[tr, l], y[tr], g[tr]):
            s[b] = R.pipe(32, 0.1).fit(H[tr][a, l], y[tr][a]).predict_proba(H[tr][b, l])[:, 1]
        notas.append(R.auc(y[tr], s))
    return cand[int(np.nanargmax(notas))]

sonda, comb, comb14, esc = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)), []
for r in range(REP):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=R.SEMENTE + r).split(escal, y, g):
        l = escolhe(tr); esc.append(l)
        sonda[te] += R.pipe(32, 0.1).fit(H[tr, l], y[tr]).predict_proba(H[te, l])[:, 1]
        comb[te] += comb_fit(tr, te, l)
        comb14[te] += comb_fit(tr, te, 14)
sonda, comb, comb14 = sonda / REP, comb / REP, comb14 / REP
naive = N["Entropia naive"]

def delta(a, b):
    uni = np.unique(g); idx = {u: np.flatnonzero(g == u) for u in uni}; d = []
    for _ in range(R.B):
        i = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
        if len(set(y[i])) == 2:
            d.append(R.auc(y[i], a[i]) - R.auc(y[i], b[i]))
    return R.auc(y, a) - R.auc(y, b), np.percentile(d, 2.5), np.percentile(d, 97.5)

out = ["# Verificação conservadora do Núcleo 3 (natural, n=%d, %d erros; %d repetições × 5 dobras)\n" % (len(y), y.sum(), REP),
       "| Detector | AUROC [IC 95%] |", "|---|---|"]
for nome, s in [("Entropia naive", naive), ("Sonda, camada por CV aninhada", sonda),
                ("Combinado (4 sinais de saída + sonda), camada por CV aninhada", comb),
                ("Combinado com camada 14 fixa (pré-definida na proposta)", comb14)]:
    out.append(f"| {nome} | {R.f(R.auc(y, s), R.ic(y, s, g, rng))} |")
for nome, s in [("aninhado", comb), ("camada 14 fixa", comb14)]:
    d, lo, hi = delta(s, naive)
    out.append(f"\nΔAUROC combinado ({nome}) − naive = {d:+.3f}, IC 95% [{lo:+.3f}; {hi:+.3f}] → "
               f"{'acima de zero' if lo > 0 else 'o intervalo inclui zero'}.")
out.append(f"\nCamadas escolhidas nas dobras: {esc}.")
(R.RES / "verifica_combinado.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
