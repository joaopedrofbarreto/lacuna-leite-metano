"""Compara três definições de pares para a meta de produtividade:
A) administrativa: mesma região imediata do IBGE
B) agrupamento: k-means sobre variáveis de contexto (sem a produtividade)
C) modelo: gradient boosting de quantil, com validação cruzada por região

Para cada definição mede:
1. validade: a lacuna em 2013-15 prevê quem ganhou posição até 2021-23?
2. potencial de metano evitável em 2023 (Tier 2 simplificado)
3. concordância entre as definições sobre os municípios prioritários
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PAINEL = Path("data/processed/painel.csv")
GEO = Path("data/processed/contexto_geo.csv")
SAIDA = Path("data/processed")
QUANTIS = {"mediana": 0.5, "p75": 0.75, "p90": 0.9}
SEMENTE = 42
CONTEXTO = ["lat", "lon", "log_area", "log_vacas", "log_dens_vacas",
            "log_pop", "log_dens_pop", "log_pib_pc"]


def ef_tier2(prod_l_ano):
    """kg CH4/vaca/ano, IPCC Tier 2 simplificado (mesmas suposições do 04)."""
    leite_dia = np.asarray(prod_l_ano) * 1.03 / 305
    ne_m = 0.386 * 450 ** 0.75
    ne_a = 0.17 * ne_m
    ne_l = leite_dia * (1.47 + 0.40 * 3.8) * 305 / 365
    de = 60
    rem = 1.123 - 4.092e-3 * de + 1.126e-5 * de**2 - 25.4 / de
    ge = (ne_m + ne_a + ne_l) / rem / (de / 100)
    return ge * 0.065 * 365 / 55.65


def montar_periodo(painel, geo, anos):
    """Médias do período por município + variáveis de contexto."""
    p = painel[painel.ano.isin(anos)]
    agg = p.groupby("cod").agg(
        prod=("prod_l_vaca", "mean"), vacas=("vacas_ordenhadas", "mean"),
        leite=("producao_leite", "mean"), pop=("populacao", "mean"),
        pib=("pib", "mean"), area=("area", "max"), n=("ano", "size"),
        cod_ri=("cod_ri", "first"), uf=("uf", "first"))
    agg = agg[(agg.n == len(anos)) & (agg.vacas > 0) & (agg["prod"] > 0)]
    agg = agg.join(geo.set_index("cod"), how="inner")
    agg["log_prod"] = np.log(agg["prod"])
    agg["log_area"] = np.log(agg.area)
    agg["log_vacas"] = np.log(agg.vacas)
    agg["log_dens_vacas"] = np.log(agg.vacas / agg.area)
    agg["log_pop"] = np.log(agg["pop"])
    agg["log_dens_pop"] = np.log(agg["pop"] / agg.area)
    agg["log_pib_pc"] = np.log(agg.pib * 1000 / agg["pop"])
    return agg.replace([np.inf, -np.inf], np.nan).dropna(subset=CONTEXTO + ["log_prod"])


# ---------------- as três definições de meta -----------------

def meta_grupo(df, coluna, q):
    """Meta = quantil q da produtividade dentro do grupo de pares."""
    return df.groupby(coluna)["prod"].transform(lambda s: s.quantile(q))


def agrupar(df, ks=(10, 20, 30, 50, 80)):
    """Definição B: k-means no contexto; escolhe k pela silhueta e mede a
    estabilidade por bootstrap (ARI) contra uma partição aleatória."""
    X = StandardScaler().fit_transform(df[CONTEXTO])
    melhor = None
    for k in ks:
        rot = KMeans(k, n_init=10, random_state=SEMENTE).fit_predict(X)
        s = silhouette_score(X, rot, sample_size=3000, random_state=SEMENTE)
        print(f"  k={k:3d} silhueta={s:.3f}")
        if melhor is None or s > melhor[1]:
            melhor = (k, s, rot)
    k, s, rot = melhor
    rng = np.random.default_rng(SEMENTE)
    ari, ari_aleat = [], []
    for _ in range(20):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        km = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(X[idx])
        ari.append(adjusted_rand_score(rot, km.predict(X)))
        ari_aleat.append(adjusted_rand_score(rot, rng.permutation(rot)))
    print(f"  escolhido k={k} (silhueta {s:.3f}); estabilidade ARI "
          f"{np.mean(ari):.2f} vs partição aleatória {np.mean(ari_aleat):.2f}")
    return rot


def meta_modelo(df, q):
    """Definição C: produtividade alcançável dado o contexto, prevista
    fora da amostra (o município nunca é previsto com a própria região)."""
    X, y = df[CONTEXTO].values, df["log_prod"].values
    pred = np.empty(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups=df["cod_ri"]):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                          max_iter=300, learning_rate=0.05,
                                          random_state=SEMENTE)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pd.Series(np.exp(pred), index=df.index)


def metas(df, rotulo_cluster):
    df = df.copy()
    df["cluster"] = rotulo_cluster
    out = {}
    for nome, q in QUANTIS.items():
        out[("A_regiao", nome)] = meta_grupo(df, "cod_ri", q)
        out[("B_cluster", nome)] = meta_grupo(df, "cluster", q)
        out[("C_modelo", nome)] = meta_modelo(df, q)
    return out


# ---------------- avaliação -----------------

def validade(painel, geo):
    print("\n=== 1. Validade: a lacuna de 2013-15 prevê o ganho até 2021-23? ===")
    ini = montar_periodo(painel, geo, [2013, 2014, 2015])
    fim = montar_periodo(painel, geo, [2021, 2022, 2023])
    comum = ini.index.intersection(fim.index)
    ini, fim = ini.loc[comum], fim.loc[comum]
    print("Agrupamento (período inicial):")
    m = metas(ini, agrupar(ini))
    # ganho relativo: crescimento do município menos o crescimento mediano do país
    cresc = np.log(fim["prod"] / ini["prod"])
    ganho = cresc - cresc.median()
    fator = np.exp(cresc.median())
    linhas = []
    for (defin, qn), meta in m.items():
        lacuna = np.log(np.maximum(meta / ini["prod"], 1))
        abaixo = lacuna > 0
        rho = spearmanr(lacuna[abaixo], ganho[abaixo]).correlation
        alcancou = (fim["prod"][abaixo] >= meta[abaixo] * fator).mean()
        linhas.append({"definicao": defin, "meta": qn, "abaixo": int(abaixo.sum()),
                       "rho_lacuna_ganho": round(rho, 3),
                       "pct_alcancou": round(100 * alcancou, 1)})
    tab = pd.DataFrame(linhas)
    print(tab.to_string(index=False))
    tab.to_csv(SAIDA / "validade_pares.csv", index=False)


def potencial(painel, geo, ano=2023):
    print(f"\n=== 2. Metano evitável em {ano} por definição de pares ===")
    df = montar_periodo(painel, geo, [ano])
    print("Agrupamento:")
    m = metas(df, agrupar(df))
    ch4_base = df.vacas * ef_tier2(df["prod"]) / 1000          # t CH4
    linhas, evit = [], {}
    for (defin, qn), meta in m.items():
        prod_meta = np.maximum(df["prod"], meta)
        vacas_meta = df.leite * 1000 / prod_meta
        ch4_meta = vacas_meta * ef_tier2(prod_meta) / 1000
        evit[(defin, qn)] = ch4_base - ch4_meta
        linhas.append({"definicao": defin, "meta": qn,
                       "pct_vacas_a_menos": round(100 * (1 - vacas_meta.sum() / df.vacas.sum()), 1),
                       "pct_ch4_evitavel": round(100 * (1 - ch4_meta.sum() / ch4_base.sum()), 1),
                       "mil_t_ch4": round(evit[(defin, qn)].sum() / 1000, 0)})
    tab = pd.DataFrame(linhas)
    print(tab.to_string(index=False))
    tab.to_csv(SAIDA / "potencial_pares.csv", index=False)

    print("\n=== 3. Concordância nos 10% de municípios prioritários (meta p75) ===")
    tops = {d: set(evit[(d, "p75")].nlargest(int(0.1 * len(df))).index)
            for d in ["A_regiao", "B_cluster", "C_modelo"]}
    nomes = list(tops)
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = tops[nomes[i]], tops[nomes[j]]
            print(f"{nomes[i]} x {nomes[j]}: {100 * len(a & b) / len(a | b):.0f}% de sobreposição")
    pd.DataFrame({f"{d}_{q}": s for (d, q), s in evit.items()}).to_csv(
        SAIDA / f"evitavel_municipio_{ano}.csv")


def main():
    painel = pd.read_csv(PAINEL, dtype={"cod": str})
    painel = painel[painel.cod_ri.notna()].sort_values(["cod", "ano"])
    # contexto sem o ano publicado (populacao 2023, PIB 2024-25): repete o
    # ultimo valor conhecido do municipio. Nao mexe na produtividade.
    painel[["populacao", "pib"]] = painel.groupby("cod")[["populacao", "pib"]].ffill()
    geo = pd.read_csv(GEO, dtype={"cod": str})
    validade(painel, geo)
    potencial(painel, geo)


if __name__ == "__main__":
    main()