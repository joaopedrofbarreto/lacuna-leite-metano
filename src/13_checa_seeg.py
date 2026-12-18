"""Confere de onde vem a emissão municipal de 'gado de leite' do SEEG.

A nota metodológica do SEEG 13 (Agropecuária, seção 2.1) diz que a população de vacas
de leite de cada município vem das vacas ordenhadas da PPM, separadas em alta e baixa
produção (limite de 2.000 L/vaca/ano), com fatores de emissão do estado.
Se for assim, dentro de cada estado e classe, emissão / vacas ordenhadas deve ser
quase constante. Este script testa isso e compara com emissão / rebanho bovino total.

Parte 2 (opcional): python src/13_checa_seeg.py CAMINHO/gases.csv
lista as categorias do arquivo bruto do SEEG, para conferir que a série usada no
painel é mesmo a fermentação entérica do gado de leite.
"""
import re
import sys
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

PAINEL = Path("data/processed/painel.csv")


def cv(s):
    return s.std() / s.mean() if len(s) > 1 and s.mean() else np.nan


def teste_proporcionalidade():
    p = pd.read_csv(PAINEL, dtype={"cod": str})
    d = p[(p.emissao_enterica_leite > 0) & (p.efetivo_bovino > 0) & (p.ano <= 2023)].copy()
    d["classe"] = np.where(d.prod_l_vaca >= 2000, "alta", "baixa")
    d["por_vaca_ordenhada"] = d.emissao_enterica_leite * 1000 / d.vacas_ordenhadas.replace(0, np.nan)
    d["por_bovino_total"] = d.emissao_enterica_leite * 1000 / d.efetivo_bovino
    print("Coeficiente de variação dentro de cada estado-ano (0 = proporcional exato):")
    a = d.groupby(["ano", "uf", "classe"]).por_vaca_ordenhada.agg(cv)
    b = d.groupby(["ano", "uf"]).por_bovino_total.agg(cv)
    print(f"  emissão / vacas ordenhadas (por estado, ano e classe): mediana {a.median():.4f}")
    print(f"  emissão / rebanho bovino total (por estado e ano):     mediana {b.median():.6f}")
    z = d[(d.ano == 2023) & (d.vacas_ordenhadas.fillna(0) == 0)]
    print(f"  municípios em 2023 com emissão de gado de leite e nenhuma vaca ordenhada: {len(z)}")
    ex = d[(d.ano == 2023) & (d.uf == d.uf.mode()[0])].nlargest(5, "efetivo_bovino")
    print("\nExemplo (2023, um estado):")
    print(ex[["cod", "vacas_ordenhadas", "efetivo_bovino", "emissao_enterica_leite",
              "por_vaca_ordenhada", "por_bovino_total"]].round(3).to_string(index=False))


def normalizar(txt):
    txt = unicodedata.normalize("NFKD", str(txt)).encode("ascii", "ignore").decode()
    txt = re.sub(r"\s*\([A-Z]{2}\)\s*$", "", txt)          # tira " (MG)" do fim, se houver
    return re.sub(r"[^a-z0-9]", "", txt.lower())


def ler_bruto(caminho):
    with open(caminho, "rb") as f:
        cab = f.readline()
    enc = "utf-8"
    try:
        cab.decode("utf-8")
    except UnicodeDecodeError:
        enc = "latin-1"
    sep = ";" if cab.count(b";") > cab.count(b",") else ","
    g = pd.read_csv(caminho, sep=sep, encoding=enc, dtype=str, low_memory=False)
    anos = [c for c in g.columns if re.fullmatch(r"\d{4}", str(c).strip())]
    for c in anos:
        v = pd.to_numeric(g[c], errors="coerce")
        if v.isna().mean() > 0.5 and g[c].notna().mean() > 0.5:   # número no formato 1.234,56
            v = pd.to_numeric(g[c].str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                              errors="coerce")
        g[c] = v
    return g, anos


def inspecionar_bruto(caminho):
    g, anos = ler_bruto(caminho)
    cat = [c for c in g.columns if c not in anos and c != "Cidade"]
    print(f"\nArquivo bruto: {caminho}  ({len(g)} linhas)")
    chave = g[cat].fillna("").astype(str).apply(lambda col: col.map(normalizar))
    alvo = chave.apply(lambda col: col.str.contains("enteric|leite")).any(axis=1)
    print("\nCombinações de categorias ligadas a fermentação entérica ou leite:")
    print(g.loc[alvo, [c for c in cat if c != "Bioma"]].drop_duplicates().to_string(index=False))
    identificar_serie(g, anos, cat, chave, caminho)


def identificar_serie(g, anos, cat, chave, caminho):
    """Para cada série de CH4 da fermentação entérica, soma por município (todos os biomas)
    e compara com o painel: qual série é a 'emissao_enterica_leite' e a que ela é proporcional."""
    sigla = Path(caminho).parent.name.upper()
    loc = pd.read_csv("data/raw/localidades.csv", dtype={"cod": str})
    loc = loc[loc.uf == sigla].assign(chave=lambda d: d.municipio.map(normalizar))
    ano = max(a for a in anos if int(a) <= 2023)
    p = pd.read_csv(PAINEL, dtype={"cod": str})
    p = p[p.ano == int(ano)].merge(loc[["cod", "chave"]], on="cod")
    ent = chave.apply(lambda col: col.str.contains("enteric")).any(axis=1)
    ch4 = g["Gás"].map(normalizar).str.contains("ch4") if "Gás" in g else True
    d = g[ent & ch4].copy()
    d["chave"] = d["Cidade"].map(normalizar)
    grupos = [c for c in cat if c not in ("Bioma", "Gás")]
    linhas = []
    for comb, sub in d.groupby(grupos, dropna=False):
        s = sub.groupby("chave")[ano].sum()
        m = p.set_index("chave").join(s.rename("serie"), how="inner")
        m = m[m.serie > 0]
        if len(m) < 30:
            continue
        r_painel = m.serie.corr(m.emissao_enterica_leite)
        linhas.append({**dict(zip(grupos, comb)), "municipios": len(m),
                       "corr_com_painel": round(r_painel, 4),
                       "razao_painel/serie": round((m.emissao_enterica_leite / m.serie).median(), 4),
                       "cv_por_bovino_total": round(cv(m.serie / m.efetivo_bovino), 4),
                       "cv_por_vaca_ordenhada": round(cv(m.serie / m.vacas_ordenhadas.replace(0, np.nan)), 4)})
    tab = pd.DataFrame(linhas)
    if tab.empty:
        print("\nNenhuma série casou com o painel (confira os nomes das cidades).")
        return
    print(f"\nSéries de CH4 da fermentação entérica em {sigla}, {ano}, comparadas com o painel:")
    print("(corr_com_painel = 1 identifica a série usada; cv perto de 0 = proporcional àquele rebanho)")
    with pd.option_context("display.max_colwidth", 40, "display.width", 250):
        print(tab.sort_values("corr_com_painel", ascending=False).to_string(index=False))


if __name__ == "__main__":
    teste_proporcionalidade()
    if len(sys.argv) > 1:
        inspecionar_bruto(sys.argv[1])