"""Figuras dos resultados (Núcleos 1–3 + robustez) para relatório e slides.

Gera em resultados/:
  fig_placar.png    — AUROC com IC 95% (bootstrap por fato) de cada sinal: natural e só afirmações
  fig_politica.png  — erros que chegam ao cliente × carga humana (R6b)
  fig_cobertura.png — o que o assistente fez, por cobertura da base (R6a)
Depende de robustez.py (mesmo carregamento) e de resultados/robustez.md (valor da sonda em CV aninhada).
"""
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import robustez as R

rng = np.random.default_rng(R.SEMENTE)
ds = {d["id"]: d for d in R.ler(R.RAIZ / "dados/dataset.jsonl")}
N = R.carregar("custom", ds)
I = R.carregar("induzido", ds)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COR = {"naive": "#1f77b4", "es": "#ff7f0e", "pt": "#2ca02c", "comb": "#9467bd", "sonda": "#d62728", "acaso": "#7f7f7f"}

# ---------- 1. placar de AUROC ----------
m_n = (N["cat"] == "incorreta") | ((N["cat"] == "correta") & N["resp"])
m_i = I["cat"] == "incorreta"
A = R.juntar(N, I, m_n, m_i, [k for k in N if isinstance(N[k], np.ndarray)])
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
sinais = [
    ("Entropia naive", "naive", lambda D: D["Entropia naive"]),
    ("Entropia semântica", "es", lambda D: D["ES"]),
    ("1 − P(True)", "pt", lambda D: 1 - D["pt_original"]),
    ("Naive + (1 − P(True))", "comb", lambda D: z(D["Entropia naive"]) + z(1 - D["pt_original"])),
]
md = (R.RES / "robustez.md").read_text(encoding="utf-8")
m = re.search(r"CV aninhada.*?AUROC ([\d.]+) \[([\d.]+); ([\d.]+)\]", md)
fig, eixos = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (titulo, D) in zip(eixos, [(f"Regime natural (n={len(N['y'])}, {N['y'].sum()} erros)", N),
                                   (f"Só afirmações (n={len(A['y'])}, {A['y'].sum()} erros)", A)]):
    nomes, vals, los, his, cores = [], [], [], [], []
    for nome, c, fn in sinais:
        s = fn(D); a = R.auc(D["y"], s); lo, hi = R.ic(D["y"], s, D["g"], rng)
        nomes.append(nome); vals.append(a); los.append(a - lo); his.append(hi - a); cores.append(COR[c])
    if D is N and m:
        a, lo, hi = map(float, m.groups())
        nomes.append("Sonda linear\n(CV aninhada)"); vals.append(a); los.append(a - lo); his.append(hi - a); cores.append(COR["sonda"])
    y = np.arange(len(nomes))[::-1]
    ax.barh(y, vals, xerr=[los, his], color=cores, alpha=.85, capsize=3)
    for yi, v in zip(y, vals):
        ax.text(0.405, yi, f"{v:.2f}", va="center", ha="left", color="white", fontweight="bold", fontsize=9)
    ax.set_yticks(y, nomes); ax.axvline(.5, ls="--", c=COR["acaso"], lw=1)
    ax.set_xlim(.4, 1); ax.set_title(titulo, fontsize=10); ax.set_xlabel("AUROC (IC 95%, bootstrap por fato)")
plt.tight_layout(); plt.savefig(R.RES / "fig_placar.png", dpi=200); plt.close()

# ---------- 2. política: erros que chegam × carga humana ----------
T = {k: np.concatenate([N[k], I[k]]) for k in ["y", "afirma", "Entropia naive", "pt_original", "ES"]}
n = len(T["y"]); Af = T["afirma"]; nA = Af.sum(); yA = T["y"][Af]; tot = T["y"].sum()
pol = [("Aleatório", "acaso", None),
       ("Entropia naive", "naive", T["Entropia naive"][Af]),
       ("Entropia semântica", "es", T["ES"][Af]),
       ("1 − P(True)", "pt", 1 - T["pt_original"][Af]),
       ("Naive + (1 − P(True))", "comb", z(T["Entropia naive"][Af]) + z(1 - T["pt_original"][Af]))]
ks = np.arange(0, nA + 1)
plt.figure(figsize=(6.2, 4))
for nome, c, s in pol:
    if s is None:
        chega = (err := yA.sum()) * (1 - ks / nA) / tot
    else:
        ordem = np.argsort(-s, kind="stable")
        chega = (yA.sum() - np.concatenate([[0], np.cumsum(yA[ordem])])) / tot
    carga = ((n - nA) + ks) / n
    plt.plot(carga * 100, chega * 100, label=nome, color=COR[c], ls="--" if s is None else "-", lw=1.8)
plt.axvline((n - nA) / n * 100, color="#bbbbbb", lw=1)
plt.text((n - nA) / n * 100 + 1, 92, "só abstenções\nvão ao humano", fontsize=8, color="#555555", va="top")
plt.xlabel("Carga humana (% das respostas encaminhadas a atendente)")
plt.ylabel("Erros que chegam ao cliente (% do total)")
plt.title(f"Natural + induzido (n={n}, {tot} erros)", fontsize=10)
plt.xlim(30, 100); plt.ylim(0, 100); plt.legend(fontsize=8, frameon=False); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(R.RES / "fig_politica.png", dpi=200); plt.close()

# ---------- 3. cobertura da base ----------
cats = [("Respondeu certo", "#2ca02c"), ("Errou (afirmou algo incorreto)", "#d62728"),
        ("Absteve corretamente", "#9ecae1"), ("Absteve sem necessidade", "#ff7f0e")]
lin = []
for rv in [True, False]:
    mm = N["resp"] == rv
    lin.append([(mm & (N["cat"] == "correta") & N["afirma"]).sum(), (mm & (N["y"] == 1)).sum(),
                (mm & (N["cat"] == "correta") & ~N["afirma"]).sum(), (mm & (N["cat"] == "abstencao")).sum()])
lin = np.array(lin, float); tot_l = lin.sum(1, keepdims=True); p = lin / tot_l * 100
fig, ax = plt.subplots(figsize=(7.5, 2.9)); esq = np.zeros(2)
rot = [f"A base tem a resposta\n(n={int(tot_l[0,0])})", f"A base não tem\n(n={int(tot_l[1,0])})"]
for j, (nome, cor) in enumerate(cats):
    ax.barh(rot, p[:, j], left=esq, color=cor, label=nome)
    for i in range(2):
        if p[i, j] >= 6:
            ax.text(esq[i] + p[i, j] / 2, i, f"{p[i, j]:.0f}%", ha="center", va="center", fontsize=8, color="black")
    esq += p[:, j]
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% das perguntas (regime natural)")
ax.legend(ncol=2, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(.45, -.32))
plt.tight_layout(); plt.savefig(R.RES / "fig_cobertura.png", dpi=200); plt.close()
print("ok: fig_placar.png, fig_politica.png, fig_cobertura.png")
