"""Checagens iniciais: dispersão da produtividade, peso da região,
concentração da produção e alcance das metas entre pares."""
from pathlib import Path
import numpy as np
import pandas as pd

PAINEL = Path("data/processed/painel.csv")
MIN_PARES = 5  # mínimo de municípios por região para formar grupo


def carregar():
    p = pd.read_csv(PAINEL, dtype={"cod": str})
    p = p[(p.vacas_ordenhadas > 0) & (p.producao_leite > 0)]
    p = p[p.cod_ri.notna()]
    p["log_prod"] = np.log(p.prod_l_vaca)
    return p


def visao_geral(p):
    print("\n=== 1. Produtividade (L/vaca/ano) ===")
    for ano in [2010, 2015, 2020, 2023, 2025]:
        x = p[p.ano == ano]
        if x.empty:
            continue
        brasil = x.producao_leite.sum() * 1000 / x.vacas_ordenhadas.sum()
        q = np.percentile(x.prod_l_vaca, [10, 25, 50, 75, 90]).round(0)
        print(f"{ano}: Brasil {brasil:,.0f} | municípios p10-p90 {q}")
    x = p[p.ano == 2023]
    print(f"Suspeitos 2023 (<100 ou >15.000 L/vaca): "
          f"{((x.prod_l_vaca < 100) | (x.prod_l_vaca > 15000)).sum()}")


def peso_da_regiao(p, ano=2023):
    print(f"\n=== 2. Quanto é contexto e quanto é diferença entre vizinhos ({ano}) ===")
    x = p[p.ano == ano].copy()
    total = x.log_prod.var()
    for nivel, col in [("UF", "uf"), ("Região intermediária", "cod_rint"),
                       ("Região imediata", "cod_ri")]:
        dentro = x.groupby(col).log_prod.transform(lambda s: s - s.mean()).var()
        print(f"{nivel:22s}: explica {100 * (1 - dentro / total):5.1f}% da variação")
    g = x.groupby("cod_ri").filter(lambda d: len(d) >= MIN_PARES).groupby("cod_ri")
    razao = g.prod_l_vaca.agg(lambda s: s.quantile(.75) / s.quantile(.25))
    print(f"Dentro da mesma região imediata, p75/p25 (mediana entre regiões): "
          f"{razao.median():.2f}")


def concentracao(p, ano=2023):
    print(f"\n=== 3. Concentração da produção ({ano}) ===")
    x = p[p.ano == ano].sort_values("producao_leite", ascending=False)
    acum = x.producao_leite.cumsum() / x.producao_leite.sum()
    print(f"Municípios que fazem 50% do leite: {(acum < .5).sum() + 1} de {len(x)}")
    print(f"Municípios que fazem 80% do leite: {(acum < .8).sum() + 1} de {len(x)}")


def alcance_metas(p, base=2015, fim=2023):
    print(f"\n=== 4. Metas entre pares (região imediata): {base} -> {fim} ===")
    b = p[p.ano == base].copy()
    b = b.groupby("cod_ri").filter(lambda d: len(d) >= MIN_PARES)
    f = p[p.ano == fim][["cod", "prod_l_vaca"]].rename(
        columns={"prod_l_vaca": "prod_fim"})
    for q, nome in [(.5, "mediana"), (.75, "p75"), (.9, "p90")]:
        b["meta"] = b.groupby("cod_ri").prod_l_vaca.transform(lambda s: s.quantile(q))
        abaixo = b[b.prod_l_vaca < b.meta].merge(f, on="cod")
        pct = 100 * (abaixo.prod_fim >= abaixo.meta).mean()
        print(f"Meta {nome:8s}: {len(abaixo)} abaixo em {base}; "
              f"{pct:.0f}% chegaram até {fim}")
    b["meta"] = b.groupby("cod_ri").prod_l_vaca.transform(lambda s: s.quantile(.75))
    x = b.merge(f, on="cod")
    x["lacuna"] = np.log(x.meta / x.prod_l_vaca)
    x["cresc"] = np.log(x.prod_fim / x.prod_l_vaca)
    r = x[["lacuna", "cresc"]].corr("spearman").iloc[0, 1]
    print(f"Correlação lacuna em {base} x crescimento até {fim}: {r:.2f}")


def main():
    p = carregar()
    print(f"Linhas válidas: {len(p)} | municípios: {p.cod.nunique()} | "
          f"regiões imediatas: {p.cod_ri.nunique()}")
    visao_geral(p)
    peso_da_regiao(p)
    concentracao(p)
    alcance_metas(p)


if __name__ == "__main__":
    main()