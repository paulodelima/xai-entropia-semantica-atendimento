"""Núcleos 2 e 3: erro confiante, regime induzido, sonda linear e detector combinado.

Uso:  python scripts/nucleo23.py
Lê (em resultados/):  resultados_custom.jsonl, rotulos_custom.jsonl, estados_custom/*.npz
      e, se existirem: resultados_induzido.jsonl, rotulos_induzido.jsonl
      dados/dataset.jsonl (campo 'grupo' = fato de origem)
Gera: resultados/nucleo23.md  (tabelas e números para o relatório)

Rótulo de erro: categoria == "incorreta" (mesmo rótulo principal da linha de base).
Toda avaliação de modelos treinados é fora da amostra, com validação cruzada agrupada por fato
(paráfrases do mesmo fato nunca ficam em treino e teste ao mesmo tempo), 5 dobras × 5 repetições.
"""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SEMENTE, REPET, DOBRAS, B = 42, 5, 5, 1000
FPR_ALVO = 0.20          # limiar de operação: 20% de falsos alarmes entre as respostas corretas
N_PCA_SONDA, N_PCA_COMB, C_REG = 32, 16, 0.1
out = []


def ler(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def arq_estado(pasta, i):
    return pasta / f"{re.sub(r'[^A-Za-z0-9_-]', '_', i)}.npz"


def carregar(fonte):
    R = {r["id"]: r for r in ler(RES / f"resultados_{fonte}.jsonl")}
    L = {r["id"]: r for r in ler(RES / f"rotulos_{fonte}.jsonl")}
    ids = [i for i in R if i in L and L[i]["categoria"] != "erro_juiz"]
    y = np.array([L[i]["categoria"] == "incorreta" for i in ids], int)
    cat = np.array([L[i]["categoria"] for i in ids])
    sinais = {
        "ES": np.array([R[i]["sinais"]["N10"]["es"] for i in ids]),
        "ES discreta": np.array([R[i]["sinais"]["N10"]["es_discreta"] for i in ids]),
        "Entropia naive": np.array([R[i]["sinais"]["N10"]["entropia_naive"] for i in ids]),
        "1 − P(True)": np.array([1 - R[i]["p_true"] for i in ids]),
    }
    return R, ids, y, cat, sinais


def estados(fonte, ids, chave):
    pasta = RES / f"estados_{fonte}"
    return np.stack([np.load(arq_estado(pasta, i))[chave] for i in ids]).astype(np.float32)


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def boot_auc(y, s, g, rng):
    uni = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in uni}
    bs = []
    for _ in range(B):
        i = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def boot_delta(y, s1, s2, g, rng):
    """IC 95% de AUROC(s1) − AUROC(s2), reamostrando fatos (pareado)."""
    uni = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in uni}
    bs = []
    for _ in range(B):
        i = np.concatenate([idx[u] for u in rng.choice(uni, len(uni))])
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i]))
    return np.mean(bs), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(a, ic=None):
    if a is None or np.isnan(a):
        return "—"
    return f"{a:.3f}" + (f" [{ic[0]:.3f}; {ic[1]:.3f}]" if ic else "")


def modelo(n_pca, n_feat):
    k = min(n_pca, n_feat)
    passos = [StandardScaler()] + ([PCA(n_components=k, random_state=SEMENTE)] if n_pca else [])
    return make_pipeline(*passos, LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000))


def oof(X, y, g, n_pca, alvo=None):
    """Predições fora da amostra, média de REPET repetições de CV agrupada e estratificada.
    alvo: rótulo de treino (padrão: y). Avaliação sempre contra y."""
    alvo = y if alvo is None else alvo
    acc = np.zeros(len(y))
    for r in range(REPET):
        cv = StratifiedGroupKFold(n_splits=DOBRAS, shuffle=True, random_state=SEMENTE + r)
        for tr, te in cv.split(X, alvo, g):
            m = modelo(n_pca, min(len(tr) - 1, X.shape[1]))
            m.fit(X[tr], alvo[tr])
            acc[te] += m.predict_proba(X[te])[:, 1]
    return acc / REPET


def limiar_fpr(s, y, fpr=FPR_ALVO):
    """Limiar que sinaliza `fpr` das respostas corretas (y == 0)."""
    return np.quantile(s[y == 0], 1 - fpr)


def main():
    rng = np.random.default_rng(SEMENTE)
    ds = {d["id"]: d for d in ler(RAIZ / "dados/dataset.jsonl")}
    R, ids, y, cat, S = carregar("custom")
    g = np.array([ds.get(i, {}).get("grupo", i) for i in ids])
    out.append(f"# Núcleos 2 e 3 — {len(ids)} respostas no regime natural, {y.sum()} erros\n")

    # ---------------- Núcleo 2a: erros confiantes naturais ----------------
    esd = S["ES discreta"]
    lim = np.median(esd[cat == "correta"])
    conf = (y == 1) & (esd <= lim)
    out.append("## Núcleo 2a — erros confiantes no regime natural\n")
    out.append(f"Critério: erro com ES discreta ≤ mediana das corretas ({lim:.3f}).")
    out.append(f"Erros confiantes: **{conf.sum()} de {y.sum()}** erros ({conf.sum() / y.sum():.0%}).")
    resp = np.array([R[i]["respondivel"] for i in ids])
    out.append(f"Entre os erros confiantes: {int((conf & resp).sum())} em perguntas respondíveis, "
               f"{int((conf & ~resp).sum())} em perguntas não cobertas.\n")
    for i in np.flatnonzero(conf)[:6]:
        r = R[ids[i]]
        out.append(f"- `{ids[i]}` ES_d={esd[i]:.2f} · Q: {r['pergunta'][:90]} · R: {r['resposta'][:120]}")
    out.append("")

    # ---------------- Núcleo 3: sondas ----------------
    out.append("## Núcleo 3 — sonda linear nos estados internos (fora da amostra)\n")
    out.append(f"Regressão logística (C = {C_REG}, classes balanceadas) sobre PCA({N_PCA_SONDA}) dos estados; "
               f"CV estratificada agrupada por fato, {DOBRAS} dobras × {REPET} repetições.\n")
    out.append("| Sonda (estado) | AUROC [IC 95%] |\n|---|---|")
    chaves = ["resp_c14", "resp_c28", "pre_c14", "pre_c28"]
    H, sondas = {}, {}
    for k in chaves:
        try:
            H[k] = estados("custom", ids, k)
        except (FileNotFoundError, KeyError) as e:
            out.append(f"| {k} | não encontrado ({e}) |")
            continue
        sondas[k] = oof(H[k], y, g, N_PCA_SONDA)
        out.append(f"| {k} | {fmt(auc(y, sondas[k]), boot_auc(y, sondas[k], g, rng))} |")
    if not sondas:
        raise SystemExit("Sem estados internos em resultados/estados_custom/.")
    melhor = max(sondas, key=lambda k: auc(y, sondas[k]))
    out.append(f"\nMelhor estado: **{melhor}** (escolhido pelo AUROC fora da amostra; ver ressalva no relatório).\n")

    # SEP: sonda treinada para prever ES alta (sem rótulos de erro)
    es10 = S["ES"]
    alvo_sep = (es10 > np.median(es10)).astype(int)
    sep = oof(H[melhor], y, g, N_PCA_SONDA, alvo=alvo_sep)
    out.append(f"Sonda estilo SEP (alvo = ES acima da mediana, sem rótulos de erro), avaliada contra o erro: "
               f"AUROC {fmt(auc(y, sep), boot_auc(y, sep, g, rng))}.\n")

    # ---------------- Detector combinado ----------------
    out.append("## Detector combinado e complementaridade\n")
    escal = np.column_stack([S["ES"], S["ES discreta"], S["Entropia naive"], S["1 − P(True)"]])
    # combinado = sinais escalares + PCA dos estados, tudo dentro da CV
    def oof_comb():
        acc = np.zeros(len(y))
        for r in range(REPET):
            cv = StratifiedGroupKFold(n_splits=DOBRAS, shuffle=True, random_state=SEMENTE + r)
            for tr, te in cv.split(escal, y, g):
                sc = StandardScaler().fit(escal[tr])
                hs = make_pipeline(StandardScaler(), PCA(n_components=N_PCA_COMB, random_state=SEMENTE)).fit(H[melhor][tr])
                Xtr = np.column_stack([sc.transform(escal[tr]), hs.transform(H[melhor][tr])])
                Xte = np.column_stack([sc.transform(escal[te]), hs.transform(H[melhor][te])])
                m = LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000).fit(Xtr, y[tr])
                acc[te] += m.predict_proba(Xte)[:, 1]
        return acc / REPET
    comb = oof_comb()
    so_saida = oof(escal, y, g, 0)
    out.append("| Detector | AUROC [IC 95%] |\n|---|---|")
    for nome, s in list(S.items()) + [("Sonda (" + melhor + ")", sondas[melhor]),
                                       ("Combinado só de saída (ES + P(True))", so_saida),
                                       ("Combinado saída + sonda", comb)]:
        out.append(f"| {nome} | {fmt(auc(y, s), boot_auc(y, s, g, rng))} |")
    base_nome = max(S, key=lambda k: auc(y, S[k]))
    d, lo, hi = boot_delta(y, comb, S[base_nome], g, rng)
    out.append(f"\n**Medida decisória** — ganho do combinado sobre o melhor sinal isolado ({base_nome}): "
               f"ΔAUROC = {auc(y, comb) - auc(y, S[base_nome]):+.3f}, IC 95% [{lo:+.3f}; {hi:+.3f}] "
               f"→ {'acima de zero' if lo > 0 else 'o intervalo inclui zero'}.")
    d2, lo2, hi2 = boot_delta(y, comb, so_saida, g, rng)
    out.append(f"Ganho do combinado sobre o combinado só de saída: ΔAUROC = {auc(y, comb) - auc(y, so_saida):+.3f}, "
               f"IC 95% [{lo2:+.3f}; {hi2:+.3f}].\n")

    # Sobreposição dos erros sinalizados (Jaccard) e cobertura dos erros confiantes
    t_b, t_s = limiar_fpr(S[base_nome], y), limiar_fpr(sondas[melhor], y)
    fb = set(np.flatnonzero((S[base_nome] > t_b) & (y == 1)))
    fs = set(np.flatnonzero((sondas[melhor] > t_s) & (y == 1)))
    jac = len(fb & fs) / max(1, len(fb | fs))
    out.append(f"A {FPR_ALVO:.0%} de falsos alarmes: {base_nome} sinaliza {len(fb)} erros, a sonda {len(fs)}, "
               f"ambos {len(fb & fs)}, só a sonda {len(fs - fb)} → Jaccard = {jac:.2f}.")
    ci = set(np.flatnonzero(conf))
    out.append(f"Dos {len(ci)} erros confiantes naturais: {base_nome} sinaliza {len(ci & fb)}, "
               f"a sonda {len(ci & fs)}, P(True) {len(ci & set(np.flatnonzero((S['1 − P(True)'] > limiar_fpr(S['1 − P(True)'], y)) & (y == 1))))}.\n")

    # ---------------- Núcleo 2b: regime induzido ----------------
    if (RES / "resultados_induzido.jsonl").exists() and (RES / "rotulos_induzido.jsonl").exists():
        Ri, idi, yi, cati, Si = carregar("induzido")
        out.append(f"## Núcleo 2b — regime induzido (trecho correto retirado), {len(idi)} perguntas\n")
        out.append(f"Incorretas (afirmou sem apoio no contexto): {yi.sum()} · abstenções corretas: {(cati == 'correta').sum()} "
                   f"· outras: {((cati != 'correta') & (yi == 0)).sum()}.")
        esdi = Si["ES discreta"]
        confi = (yi == 1) & (esdi <= lim)
        out.append(f"Erros confiantes no regime induzido (mesmo limiar, {lim:.3f}): **{confi.sum()} de {yi.sum()}**.\n")
        gi = np.array([str(Ri[i].get("grupo", i)) for i in idi])
        # sonda e combinado treinados no regime natural, aplicados ao induzido (transferência)
        Hi = estados("induzido", idi, melhor)
        sonda_full = modelo(N_PCA_SONDA, H[melhor].shape[1]).fit(H[melhor], y)
        si = sonda_full.predict_proba(Hi)[:, 1]
        sc = StandardScaler().fit(escal)
        hs = make_pipeline(StandardScaler(), PCA(n_components=N_PCA_COMB, random_state=SEMENTE)).fit(H[melhor])
        mc = LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000).fit(
            np.column_stack([sc.transform(escal), hs.transform(H[melhor])]), y)
        escal_i = np.column_stack([Si["ES"], Si["ES discreta"], Si["Entropia naive"], Si["1 − P(True)"]])
        ci_ = mc.predict_proba(np.column_stack([sc.transform(escal_i), hs.transform(Hi)]))[:, 1]
        out.append("| Sinal no regime induzido | AUROC [IC 95%] |\n|---|---|")
        for nome, s in list(Si.items()) + [("Sonda (treinada no natural)", si), ("Combinado (treinado no natural)", ci_)]:
            out.append(f"| {nome} | {fmt(auc(yi, s), boot_auc(yi, s, gi, rng) if len(set(yi)) == 2 else None)} |")
        out.append("")
        out.append("> Leitura: no regime induzido, toda afirmação é erro e toda abstenção é acerto, então o rótulo "
                   "se confunde com \"afirmou ou se absteve\". A análise 2c isola a pergunta que importa para a decisão.\n")

        # ---------------- Núcleo 2c: só respostas que afirmam algo (natural + induzido) ----------------
        resp_n = np.array([R[i]["respondivel"] for i in ids])
        m_nat = (cat == "incorreta") | ((cat == "correta") & resp_n)          # afirmações no natural
        m_ind = cati == "incorreta"                                           # afirmações sem apoio no induzido
        y_mix = np.concatenate([y[m_nat], np.ones(m_ind.sum(), int)])
        g_ind = np.array([ds.get(i[4:], {}).get("grupo", i[4:]) if i.startswith("ind_") else i for i in idi])
        g_mix = np.concatenate([g[m_nat], g_ind[m_ind]])
        S_mix = {k: np.concatenate([S[k][m_nat], Si[k][m_ind]]) for k in S}
        H_mix = np.vstack([H[melhor][m_nat], Hi[m_ind]])
        escal_mix = np.column_stack([S_mix["ES"], S_mix["ES discreta"], S_mix["Entropia naive"], S_mix["1 − P(True)"]])
        out.append(f"## Núcleo 2c — só respostas que afirmam algo: apoiadas × sem apoio\n")
        out.append(f"{int(m_nat.sum())} afirmações do regime natural ({int(y[m_nat].sum())} sem apoio) + "
                   f"{int(m_ind.sum())} afirmações sem apoio do regime induzido = {len(y_mix)} respostas, "
                   f"{int(y_mix.sum())} sem apoio. Sonda e combinado avaliados por CV agrupada por fato neste conjunto.\n")
        conf_mix = (y_mix == 1) & (S_mix["ES discreta"] <= lim)
        out.append(f"Erros confiantes neste conjunto (ES discreta ≤ {lim:.3f}): {int(conf_mix.sum())} de {int(y_mix.sum())}.\n")
        sonda_mix = oof(H_mix, y_mix, g_mix, N_PCA_SONDA)
        acc = np.zeros(len(y_mix))
        for r in range(REPET):
            cv = StratifiedGroupKFold(n_splits=DOBRAS, shuffle=True, random_state=SEMENTE + r)
            for tr, te in cv.split(escal_mix, y_mix, g_mix):
                sc_ = StandardScaler().fit(escal_mix[tr])
                hs_ = make_pipeline(StandardScaler(), PCA(n_components=N_PCA_COMB, random_state=SEMENTE)).fit(H_mix[tr])
                m_ = LogisticRegression(C=C_REG, class_weight="balanced", max_iter=5000).fit(
                    np.column_stack([sc_.transform(escal_mix[tr]), hs_.transform(H_mix[tr])]), y_mix[tr])
                acc[te] += m_.predict_proba(np.column_stack([sc_.transform(escal_mix[te]), hs_.transform(H_mix[te])]))[:, 1]
        comb_mix = acc / REPET
        out.append("| Sinal (afirmações) | AUROC [IC 95%] |\n|---|---|")
        for nome, s_ in list(S_mix.items()) + [("Sonda (" + melhor + ", CV)", sonda_mix), ("Combinado saída + sonda (CV)", comb_mix)]:
            out.append(f"| {nome} | {fmt(auc(y_mix, s_), boot_auc(y_mix, s_, g_mix, rng))} |")
        b_mix = max(S_mix, key=lambda k: auc(y_mix, S_mix[k]))
        _, lo3, hi3 = boot_delta(y_mix, comb_mix, S_mix[b_mix], g_mix, rng)
        out.append(f"\nGanho do combinado sobre o melhor sinal de saída ({b_mix}): "
                   f"ΔAUROC = {auc(y_mix, comb_mix) - auc(y_mix, S_mix[b_mix]):+.3f}, IC 95% [{lo3:+.3f}; {hi3:+.3f}].")
        cm = set(np.flatnonzero(conf_mix))
        def sinaliza(s_):
            return set(np.flatnonzero((s_ > limiar_fpr(s_, y_mix)) & (y_mix == 1)))
        out.append(f"Dos {len(cm)} erros confiantes deste conjunto, a {FPR_ALVO:.0%} de falsos alarmes: "
                   f"{b_mix} sinaliza {len(cm & sinaliza(S_mix[b_mix]))}, ES {len(cm & sinaliza(S_mix['ES']))}, "
                   f"a sonda {len(cm & sinaliza(sonda_mix))}, o combinado {len(cm & sinaliza(comb_mix))}.\n")
    else:
        out.append("## Núcleo 2b — regime induzido\n\nAinda sem resultados/rótulos do regime induzido.\n")

    (RES / "nucleo23.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
