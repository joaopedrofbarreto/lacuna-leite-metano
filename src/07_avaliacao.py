"""Aula 5: a diferença entre as definições de pares é real ou ruído?

Compara, com bootstrap pareado, a validade de cada definição de pares:
correlação de Spearman entre a lacuna em 2013-15 e o ganho relativo até
2021-23, calculada para TODOS os municípios (lacuna zero para quem já está
acima da meta), para que todas as definições usem a mesma amostra.

Inclui variantes de robustez:
- B com k fixo (10, 30, 80, 150) em vez de escolher k pela silhueta;
- C sem latitude e longitude (para ver se o modelo só reproduz a geografia).
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

# reaproveita as funções do 06 (o nome começa com número, por isso o importlib)
_spec = importlib.util.spec_from_file_location("pares", Path("src/06_pares.py"))
pares = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pares)

SAIDA = Path("data/processed")
N_BOOT = 1000
Q = 0.75  # meta principal; troque para 0.5 ou 0.9 para os outros cenários
SEMENTE = 42


def meta_kmeans(df, cols, k):
    X = StandardScaler().fit_transform(df[cols])
    rot = KMeans(k, n_init=10, random_state=SEMENTE).fit_predict(X)
    return df.assign(_g=rot).groupby("_g")["prod"].transform(lambda s: s.quantile(Q))


def meta_gbm(df, cols):
    X, y = df[cols].values, df["log_prod"].values
    pred = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=df["cod_ri"]):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=Q, max_iter=300,
                                          learning_rate=0.05, random_state=SEMENTE)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pd.Series(np.exp(pred), index=df.index)


def holm(pvals):
    """Correção de Holm para comparações múltiplas."""
    ordem = np.argsort(pvals)
    ajust = np.empty(len(pvals))
    acum = 0.0
    for i, j in enumerate(ordem):
        acum = max(acum, (len(pvals) - i) * pvals[j])
        ajust[j] = min(acum, 1.0)
    return ajust


def main():
    painel = pd.read_csv(pares.PAINEL, dtype={"cod": str})
    painel = painel[painel.cod_ri.notna()].sort_values(["cod", "ano"])
    painel[["populacao", "pib"]] = painel.groupby("cod")[["populacao", "pib"]].ffill()
    geo = pd.read_csv(pares.GEO, dtype={"cod": str})

    ini = pares.montar_periodo(painel, geo, [2013, 2014, 2015])
    fim = pares.montar_periodo(painel, geo, [2021, 2022, 2023])
    comum = ini.index.intersection(fim.index)
    ini, fim = ini.loc[comum], fim.loc[comum]
    cresc = np.log(fim["prod"] / ini["prod"])
    ganho = (cresc - cresc.median()).values

    sem_geo = [c for c in pares.CONTEXTO if c not in ("lat", "lon")]
    metas = {
        "A_regiao": pares.meta_grupo(ini, "cod_ri", Q),
        "B_k10": meta_kmeans(ini, pares.CONTEXTO, 10),
        "B_k30": meta_kmeans(ini, pares.CONTEXTO, 30),
        "B_k80": meta_kmeans(ini, pares.CONTEXTO, 80),
        "B_k150": meta_kmeans(ini, pares.CONTEXTO, 150),
        "C_modelo": meta_gbm(ini, pares.CONTEXTO),
        "C_sem_latlon": meta_gbm(ini, sem_geo),
    }
    lacunas = {d: np.log(np.maximum(m / ini["prod"], 1)).values for d, m in metas.items()}

    tabs = []
    for nome, g in [("ganho_vs_Brasil", ganho),
                    ("ganho_vs_propria_regiao",
                     (cresc - cresc.groupby(ini["cod_ri"]).transform("median")).values)]:
        tabs.append(avaliar(lacunas, g, nome))
    pd.concat(tabs).to_csv(SAIDA / f"avaliacao_pares_q{int(Q * 100)}.csv", index=False)


def avaliar(lacunas, ganho, nome):
    """Bootstrap pareado: as mesmas reamostras para todas as definições."""
    rng = np.random.default_rng(SEMENTE)
    n = len(ganho)
    boot = {d: np.empty(N_BOOT) for d in lacunas}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for d, lac in lacunas.items():
            boot[d][b] = spearmanr(lac[idx], ganho[idx]).correlation
    rho_a = spearmanr(lacunas["A_regiao"], ganho).correlation
    linhas = []
    for d, lac in lacunas.items():
        rho = spearmanr(lac, ganho).correlation
        lo, hi = np.percentile(boot[d], [2.5, 97.5])
        dif = boot[d] - boot["A_regiao"]
        p = 1.0 if d == "A_regiao" else min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean()))
        linhas.append({"resultado": nome, "definicao": d, "rho": round(rho, 3),
                       "ic95": f"[{lo:.3f}; {hi:.3f}]", "dif_vs_A": round(rho - rho_a, 3),
                       "p_bruto": p})
    tab = pd.DataFrame(linhas)
    outras = tab.definicao != "A_regiao"
    tab.loc[outras, "p_holm"] = holm(tab.loc[outras, "p_bruto"].values)
    tab[["p_bruto", "p_holm"]] = tab[["p_bruto", "p_holm"]].round(4)
    print(f"\n=== Validade das definições ({nome}; meta = quantil {Q}; {n} municípios; "
          f"{N_BOOT} reamostras) ===")
    print(tab.drop(columns="resultado").to_string(index=False))
    return tab


if __name__ == "__main__":
    main()