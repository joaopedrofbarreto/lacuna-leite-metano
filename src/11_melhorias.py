"""Duas tentativas de melhorar os pares por aprendizado de máquina, com o mesmo teste do 07.

1. Clima e relevo: as formas B e C passam a ver temperatura, chuva, seca e altitude
   (data/processed/clima.csv, do 10_clima.py), além do contexto socioeconômico.
2. Modelo híbrido (D): os pares continuam sendo a região imediata, mas o modelo
   ajusta a meta de cada município pelo seu contexto. Ele aprende a posição
   alcançável do município DENTRO da região (log da produtividade menos a mediana
   da região), em vez do nível absoluto, que era o ponto fraco da forma C.

Mesma amostra, mesmo bootstrap pareado (1000 reamostras) e correção de Holm do 07,
sempre comparando com A_regiao. Saídas:
  resultados/tab_melhorias_q75.csv   validade de cada definição
  resultados/tab_melhorias_potencial.csv   metano evitável em 2023 com cada definição
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold


def carregar(nome, arq):
    spec = importlib.util.spec_from_file_location(nome, Path("src") / arq)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pares = carregar("pares", "06_pares.py")
aval = carregar("aval", "07_avaliacao.py")

CLIMA = ["temp_media", "sazon_temp", "temp_max_quente", "chuva_anual", "sazon_chuva",
         "chuva_tri_seco", "altitude"]
CTX = pares.CONTEXTO
CTX_CLIMA = CTX + CLIMA
OUT = Path("resultados")
Q = aval.Q
SEMENTE = 42


def meta_hibrida(df, cols):
    """Forma D: meta = mediana da região x ajuste previsto pelo contexto.
    O alvo é a posição do município dentro da própria região; a validação cruzada
    continua separando regiões inteiras, então o município nunca entra no treino
    da sua previsão."""
    med = df.groupby("cod_ri")["log_prod"].transform("median")
    X, y = df[cols].values, (df["log_prod"] - med).values
    pred = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=df["cod_ri"]):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=Q, max_iter=300,
                                          learning_rate=0.05, random_state=SEMENTE)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pd.Series(np.exp(med.values + pred), index=df.index)


TEM_CLIMA = Path("data/processed/clima.csv").exists()


def definicoes(df):
    d = {
        "A_regiao": pares.meta_grupo(df, "cod_ri", Q),
        "B_k150": aval.meta_kmeans(df, CTX, 150),
        "B_k150_clima": aval.meta_kmeans(df, CTX_CLIMA, 150),
        "C_modelo": aval.meta_gbm(df, CTX),
        "C_clima": aval.meta_gbm(df, CTX_CLIMA),
        "D_hibrido": meta_hibrida(df, CTX),
        "D_hibrido_clima": meta_hibrida(df, CTX_CLIMA),
    } if TEM_CLIMA else {
        "A_regiao": pares.meta_grupo(df, "cod_ri", Q),
        "B_k150": aval.meta_kmeans(df, CTX, 150),
        "C_modelo": aval.meta_gbm(df, CTX),
        "D_hibrido": meta_hibrida(df, CTX),
    }
    return d


def preparar(painel, geo, clima, anos):
    df = pares.montar_periodo(painel, geo, anos)
    if clima is None:
        return df
    return df.join(clima.set_index("cod"), how="inner").dropna(subset=CLIMA)


def potencial(painel, geo, clima, ano=2023):
    """Metano evitável em 2023 com cada definição (mesma conta do 06), com e sem
    os municípios de pecuária mista (mesmo critério do 09)."""
    df = preparar(painel, geo, clima, [ano])
    p = painel[painel.ano == ano].set_index("cod")
    frac = (p.vacas_ordenhadas / p.efetivo_bovino).reindex(df.index)
    mista = (df["prod"] < 500) | (frac < frac.quantile(0.25))
    base = df.vacas * pares.ef_tier2(df["prod"]) / 1000
    linhas = []
    for d, meta in definicoes(df).items():
        prod_meta = np.maximum(df["prod"], meta)
        vacas_meta = df.leite * 1000 / prod_meta
        evit = base - vacas_meta * pares.ef_tier2(prod_meta) / 1000
        linhas.append({"definicao": d,
                       "pct_ch4_evitavel": round(100 * evit.sum() / base.sum(), 1),
                       "mil_t_todos": round(evit.sum() / 1000, 1),
                       "mil_t_sem_pecuaria_mista": round(evit[~mista].sum() / 1000, 1)})
    tab = pd.DataFrame(linhas)
    print(f"\n=== Metano evitável em {ano} (meta = quantil {Q}) ===")
    print(tab.to_string(index=False))
    tab.to_csv(OUT / "tab_melhorias_potencial.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    painel = pd.read_csv(pares.PAINEL, dtype={"cod": str})
    painel = painel[painel.cod_ri.notna()].sort_values(["cod", "ano"])
    painel[["populacao", "pib"]] = painel.groupby("cod")[["populacao", "pib"]].ffill()
    geo = pd.read_csv(pares.GEO, dtype={"cod": str})
    if TEM_CLIMA:
        clima = pd.read_csv("data/processed/clima.csv", dtype={"cod": str})
    else:
        clima = None
        print("clima.csv não encontrado: rodando só as versões sem clima (rode o 10_clima.py depois)")

    ini = preparar(painel, geo, clima, [2013, 2014, 2015])
    fim = pares.montar_periodo(painel, geo, [2021, 2022, 2023])
    comum = ini.index.intersection(fim.index)
    ini, fim = ini.loc[comum], fim.loc[comum]
    cresc = np.log(fim["prod"] / ini["prod"])
    print(f"{len(ini)} municípios com dados nos dois períodos")

    lacunas = {d: np.log(np.maximum(m / ini["prod"], 1)).values for d, m in definicoes(ini).items()}
    tabs = [aval.avaliar(lacunas, (cresc - cresc.median()).values, "ganho_vs_Brasil"),
            aval.avaliar(lacunas, (cresc - cresc.groupby(ini["cod_ri"]).transform("median")).values,
                         "ganho_vs_propria_regiao")]
    pd.concat(tabs).to_csv(OUT / f"tab_melhorias_q{int(Q * 100)}.csv", index=False)
    potencial(painel, geo, clima)


if __name__ == "__main__":
    main()