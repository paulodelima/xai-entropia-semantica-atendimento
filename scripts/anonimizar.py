"""Anonimiza a base de conhecimento exportada.

Uso:  python scripts/anonimizar.py
Lê:   dados/base_bruta/*.md|.txt|.docx|.pdf
Gera: dados/base_anonimizada.md
      dados/relatorio_anonimizacao.txt  (substituições feitas + linhas suspeitas para revisão manual)

A anonimização automática NÃO é completa: revise o relatório e edite a base anonimizada à mão
antes de gerar o dataset.
"""
import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
BRUTA = RAIZ / "dados" / "base_bruta"
SAIDA = RAIZ / "dados" / "base_anonimizada.md"
RELATORIO = RAIZ / "dados" / "relatorio_anonimizacao.txt"
CFG = json.loads((RAIZ / "config" / "anonimizacao.json").read_text(encoding="utf-8"))


def ler(p: Path):
    suf = p.suffix.lower()
    if suf in (".md", ".txt"):
        return p.read_text(encoding="utf-8", errors="ignore")
    if suf == ".docx":
        import docx
        d = docx.Document(str(p))
        linhas = [par.text for par in d.paragraphs]
        for tab in d.tables:  # tabelas de preço costumam estar em tabela
            for lin in tab.rows:
                linhas.append(" | ".join(c.text.strip() for c in lin.cells))
        return "\n".join(linhas)
    if suf == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    return None


def casar_caixa(orig: str, novo: str) -> str:
    if orig.isupper() and len(orig) > 1:
        return novo.upper()
    if orig[:1].isupper():
        return novo[:1].upper() + novo[1:]
    return novo


contagem = {}


def sub(padrao, repl, texto, rotulo, flags=re.IGNORECASE):
    def f(m):
        contagem[rotulo] = contagem.get(rotulo, 0) + 1
        r = repl(m) if callable(repl) else repl
        return casar_caixa(m.group(0), r) if not callable(repl) else r
    return re.sub(padrao, f, texto, flags=flags)


def mapear_distintos(padrao, prefixo, texto, rotulo, letras=True):
    """Substitui cada ocorrência distinta por um rótulo consistente (Modelo A, Modelo B...)."""
    mapa = {}

    def f(m):
        chave = re.sub(r"\s+", " ", m.group(0).strip().lower())
        if chave not in mapa:
            i = len(mapa)
            mapa[chave] = f"{prefixo} {chr(65 + i) if letras and i < 26 else i + 1}"
        contagem[rotulo] = contagem.get(rotulo, 0) + 1
        return mapa[chave]
    return re.sub(padrao, f, texto, flags=re.IGNORECASE), mapa


def anonimizar(t: str):
    mapas = {}
    # 1) Dados pessoais / identificadores
    t = sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", t, "email")
    t = sub(r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|com\.br|net|br)(?:/\S*)?)", "[SITE]", t, "site")
    t = sub(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b", "[CNPJ]", t, "cnpj")
    t = sub(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b", "[CPF]", t, "cpf")
    t = sub(r"\b\d{5}-\d{3}\b", "[CEP]", t, "cep")
    t = sub(r"(\+?55\s?)?\(?\b\d{2}\)?\s?9?\d{4}[-\s]?\d{4}\b", "[TELEFONE]", t, "telefone")
    t, mapas["enderecos"] = mapear_distintos(
        r"\b(?:Rua|R\.|Avenida|Av\.?|Travessa|Tv\.|Alameda|Estrada|Rodovia|Rod\.)\s+[^\n,;]+(?:,\s*(?:n[ºo°]\.?\s*)?\d+[A-Za-z]?)?",
        "Endereço", t, "endereco", letras=False)
    # 2) Nome do cliente
    for p in CFG["nomes_cliente"]:
        t = sub(rf"\b{p}\b", CFG["nome_ficticio"], t, "nome_cliente")
    # 3) Marcas e modelos (revelam o tipo de veículo)
    t, mapas["marcas"] = mapear_distintos(r"\b(?:" + "|".join(CFG["marcas"]) + r")\b", "Marca", t, "marca")
    t, mapas["modelos"] = mapear_distintos(r"\b(?:" + "|".join(CFG["modelos"]) + r")\b", "Modelo", t, "modelo")
    # 4) Termos genéricos
    for p, r in CFG["substituicoes"]:
        t = sub(rf"\b{p}\b", r, t, f"termo:{p}")
    # 5) Concordância de gênero depois da troca de termos (substantivo feminino -> 'veículo')
    fem_masc = {"a": "o", "uma": "um", "da": "do", "na": "no", "pela": "pelo", "esta": "este", "essa": "esse",
                "sua": "seu", "nossa": "nosso", "minha": "meu", "cada": "cada", "outra": "outro", "nova": "novo",
                "as": "os", "das": "dos", "nas": "nos", "pelas": "pelos", "estas": "estes", "essas": "esses",
                "suas": "seus", "nossas": "nossos", "minhas": "meus", "outras": "outros", "umas": "uns"}
    padrao = r"\b(" + "|".join(fem_masc) + r")(\s+)(veículos?)\b"
    t = re.sub(padrao, lambda m: casar_caixa(m.group(1), fem_masc[m.group(1).lower()]) + m.group(2) + m.group(3),
               t, flags=re.IGNORECASE)
    return t, mapas


def main():
    arquivos = sorted(p for p in BRUTA.iterdir() if p.suffix.lower() in (".md", ".txt", ".docx", ".pdf"))
    if not arquivos:
        raise SystemExit(f"Nenhum arquivo em {BRUTA}. Coloque o export da base lá (.md, .txt, .docx ou .pdf).")
    partes = []
    for p in arquivos:
        txt = ler(p)
        if txt and txt.strip():
            partes.append(f"# Documento: {len(partes) + 1}\n\n{txt.strip()}\n")
    bruto = "\n\n".join(partes)
    anon, mapas = anonimizar(bruto)
    SAIDA.write_text(anon, encoding="utf-8")

    linhas = anon.splitlines()
    susp = []
    for i, l in enumerate(linhas, 1):
        for p in CFG["suspeitos"]:
            if re.search(p, l, flags=re.IGNORECASE):
                susp.append(f"  L{i:>5} [{p}] {l.strip()[:160]}")
                break
    rel = ["RELATÓRIO DE ANONIMIZAÇÃO (privado)", "",
           f"Arquivos lidos: {len(arquivos)}  |  caracteres: {len(anon)}", "", "Substituições:"]
    rel += [f"  {k}: {v}" for k, v in sorted(contagem.items())]
    rel += ["", "Mapeamentos (original -> rótulo):"]
    for nome, m in mapas.items():
        for k, v in m.items():
            rel.append(f"  [{nome}] {k} -> {v}")
    rel += ["", f"Linhas suspeitas para revisão manual ({len(susp)}):"] + susp
    RELATORIO.write_text("\n".join(rel), encoding="utf-8")
    print(f"OK: {SAIDA.name} ({len(anon)} caracteres). {len(susp)} linhas suspeitas em {RELATORIO.name}.")
    print("Revise o relatório e corrija a base anonimizada à mão antes do próximo passo.")


if __name__ == "__main__":
    main()
