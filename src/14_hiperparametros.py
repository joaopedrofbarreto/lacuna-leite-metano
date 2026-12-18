"""Busca de hiperparâmetros para os modelos C (boosting) e D (híbrido).

Pergunta: o modelo perdeu para a região imediata por causa de uma configuração ruim?
Testa 12 combinações por modelo, com a mesma validação cruzada por região.
Cada combinação é avaliada pelo teste principal (rho de Spearman entre a lacuna de
2013-15 e o ganho até 2021-23 em relação à própria região). A melhor de cada modelo
vai para o bootstrap pareado com Holm contra a região imediata (A).

Atenção: escolher a melhor combinação no próprio teste favorece o modelo. Se mesmo
assim ele não superar A, a hipótese de "configuração ruim" fica descartada.
Saídas: resultados/tab_hiperparametros.csv e resultados/tab_hiperparametros_melhor.csv
"""
import importlib.util
import itertools
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold


def carregar(nome, arq):
    spec = importlib.util.spec_from_file_location(nome, Path("src") / arq)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pares = carregar("pares", "06_pares.py")
aval = carregar("aval", "07_avaliacao.py")
Q = aval.Q
CTX = pares.CONTEXTO
OUT = Path("resultados")

GRADE = {
    "learning_rate": [0.03, 0.1],
    "max_depth": [3, None],
    "min_samples_leaf": [20, 100],
    "max_iter": [150, 500],
}
GRADE = [dict(zip(GRADE, v)) for v in itertools.product(*GRADE.values())]
GRADE = [g for g in GRADE if not (g["learning_rate"] == 0.1 and g["max_iter"] == 500)]  # 12 combinações


def prever(df, alvo, prm):
    X, y = df[CTX].values, alvo.values
    pred = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=df["cod_ri"]):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=Q, random_state=42, **prm)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def meta_C(df, prm):
    return pd.Series(np.exp(prever(df, df["log_prod"], prm)), index=df.index)


def meta_D(df, prm):
    med = df.groupby("cod_ri")["log_prod"].transform("median")
    return pd.Series(np.exp(med.values + prever(df, df["log_prod"] - med, prm)), index=df.index)


def lacuna(meta, prod):
    return np.log(np.maximum(meta / prod, 1)).values


def main():
    OUT.mkdir(exist_ok=True)
    painel = pd.read_csv(pares.PAINEL, dtype={"cod": str})
    painel = painel[painel.cod_ri.notna()].sort_values(["cod", "ano"])
    painel[["populacao", "pib"]] = painel.groupby("cod")[["populacao", "pib"]].ffill()
    geo = pd.read_csv(pares.GEO, dtype={"cod": str})
    ini = pares.montar_periodo(painel, geo, [2013, 2014, 2015])
    fim = pares.montar_periodo(painel, geo, [2021, 2022, 2023])
    comum = ini.index.intersection(fim.index)
    ini, fim = ini.loc[comum], fim.loc[comum]
    cresc = np.log(fim["prod"] / ini["prod"])
    ganho_reg = (cresc - cresc.groupby(ini["cod_ri"]).transform("median")).values
    ganho_br = (cresc - cresc.median()).values
    print(f"{len(ini)} municípios; {len(GRADE)} combinações por modelo")

    rho_A = spearmanr(lacuna(pares.meta_grupo(ini, "cod_ri", Q), ini["prod"]), ganho_reg).correlation
    linhas, metas = [], {}
    t0 = time.time()
    for nome, f in (("C", meta_C), ("D", meta_D)):
        for i, prm in enumerate(GRADE):
            m = f(ini, prm)
            lac = lacuna(m, ini["prod"])
            linhas.append({"modelo": nome, **{k: str(v) for k, v in prm.items()},
                           "rho_vs_regiao": round(spearmanr(lac, ganho_reg).correlation, 4),
                           "rho_vs_Brasil": round(spearmanr(lac, ganho_br).correlation, 4)})
            metas[(nome, i)] = m
            print(f"  {nome} {i + 1:2d}/{len(GRADE)}  rho vs região = {linhas[-1]['rho_vs_regiao']:.3f}"
                  f"   ({time.time() - t0:.0f} s)", flush=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(OUT / "tab_hiperparametros.csv", index=False)
    print(f"\nRegião imediata (A): rho vs região = {rho_A:.3f}")
    print(tab.sort_values("rho_vs_regiao", ascending=False).to_string(index=False))

    # melhor combinação de cada modelo contra A, com bootstrap pareado e Holm
    melhor = {}
    for nome in ("C", "D"):
        sub = tab[tab.modelo == nome]
        i = int(sub.rho_vs_regiao.values.argmax())
        melhor[f"{nome}_melhor"] = lacuna(metas[(nome, i)], ini["prod"])
        print(f"melhor {nome}: {GRADE[i]}")
    lacunas = {"A_regiao": lacuna(pares.meta_grupo(ini, "cod_ri", Q), ini["prod"]), **melhor}
    res = aval.avaliar(lacunas, ganho_reg, "ganho_vs_propria_regiao (melhor hiperparâmetro)")
    res.to_csv(OUT / "tab_hiperparametros_melhor.csv", index=False)


if __name__ == "__main__":
    main()