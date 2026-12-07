"""Teste justo das metas e primeira estimativa do metano evitável."""
from pathlib import Path
import numpy as np
import pandas as pd

PAINEL = Path("data/processed/painel.csv")
MIN_PARES = 5


def ef_tier2(prod_l_ano):
    """Fator de emissão entérica (kg CH4/vaca/ano), IPCC Tier 2 simplificado.
    Suposições padrão: vaca de 450 kg a pasto, gordura 3,8%, 305 dias de
    lactação, digestibilidade 60%, Ym 6,5%."""
    leite_dia = np.asarray(prod_l_ano) * 1.03 / 305
    ne_m = 0.386 * 450 ** 0.75
    ne_a = 0.17 * ne_m
    ne_l = leite_dia * (1.47 + 0.40 * 3.8) * 305 / 365
    de = 60
    rem = 1.123 - 4.092e-3 * de + 1.126e-5 * de**2 - 25.4 / de
    ge = (ne_m + ne_a + ne_l) / rem / (de / 100)
    return ge * 0.065 * 365 / 55.65


def carregar():
    p = pd.read_csv(PAINEL, dtype={"cod": str})
    p = p[(p.vacas_ordenhadas > 0) & (p.producao_leite > 0) & p.cod_ri.notna()]
    p["Brasil"] = "BR"
    return p


def media_periodo(p, anos):
    """Média de 3 anos por município, para reduzir o ruído de um ano isolado."""
    x = p[p.ano.isin(anos)].groupby("cod").agg(
        prod=("prod_l_vaca", "mean"), uf=("uf", "first"),
        cod_ri=("cod_ri", "first"), n=("ano", "size"))
    return x[x.n == len(anos)]


def teste_justo(p):
    print("\n=== A. Teste justo das metas (médias 2013-15 -> 2021-23) ===")
    b = media_periodo(p, [2013, 2014, 2015])
    f = media_periodo(p, [2021, 2022, 2023])
    x = b.join(f[["prod"]], rsuffix="_fim", how="inner")
    x = x.groupby("cod_ri").filter(lambda d: len(d) >= MIN_PARES)
    # posição relativa: produtividade / mediana da região no mesmo período
    x["rel_ini"] = x["prod"] / x.groupby("cod_ri")["prod"].transform("median")
    x["rel_fim"] = x["prod_fim"] / x.groupby("cod_ri")["prod_fim"].transform("median")
    for q, nome in [(.5, "mediana"), (.75, "p75"), (.9, "p90")]:
        meta_ini = x.groupby("cod_ri")["rel_ini"].transform(lambda s: s.quantile(q))
        abaixo = x[x.rel_ini < meta_ini]
        alcancou = (abaixo.rel_fim >= meta_ini[abaixo.index]).mean()
        print(f"Meta {nome:8s} (relativa à região): {len(abaixo)} abaixo; "
              f"{100 * alcancou:.0f}% alcançaram descontando o crescimento geral")
    x["lacuna"] = -np.log(x.rel_ini)
    x["ganho_rel"] = np.log(x.rel_fim / x.rel_ini)
    r = x[["lacuna", "ganho_rel"]].corr("spearman").iloc[0, 1]
    print(f"Lacuna inicial x ganho relativo (médias de 3 anos): {r:.2f}")


def potencial(p, ano=2023):
    print(f"\n=== B. Metano evitável em {ano} (Tier 2 simplificado) ===")
    x = p[p.ano == ano].copy()
    ch4_atual = (x.vacas_ordenhadas * ef_tier2(x.prod_l_vaca)).sum() / 1e6
    seeg = x.emissao_enterica_leite.sum() / 1e3
    print(f"CH4 atual (Tier 2): {ch4_atual:,.0f} mil t | SEEG: {seeg:,.0f} mil t")
    print(f"{'pares':16s} {'meta':8s} {'vacas a menos':>14s} {'CH4 evitável':>14s}")
    for nome, col in [("Brasil", "Brasil"), ("UF", "uf"), ("Região imediata", "cod_ri")]:
        y = x.groupby(col).filter(lambda d: len(d) >= MIN_PARES).copy()
        for q, qn in [(.5, "mediana"), (.75, "p75"), (.9, "p90")]:
            meta = y.groupby(col).prod_l_vaca.transform(lambda s: s.quantile(q))
            prod_meta = np.maximum(y.prod_l_vaca, meta)
            vacas_meta = y.producao_leite * 1000 / prod_meta
            ch4_meta = (vacas_meta * ef_tier2(prod_meta)).sum() / 1e6
            ch4_base = (y.vacas_ordenhadas * ef_tier2(y.prod_l_vaca)).sum() / 1e6
            menos = 1 - vacas_meta.sum() / y.vacas_ordenhadas.sum()
            print(f"{nome:16s} {qn:8s} {100 * menos:13.1f}% "
                  f"{100 * (1 - ch4_meta / ch4_base):12.1f}% "
                  f"({ch4_base - ch4_meta:,.0f} mil t)")


def main():
    p = carregar()
    teste_justo(p)
    potencial(p)


if __name__ == "__main__":
    main()