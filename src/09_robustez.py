"""Duas checagens de robustez antes da escrita.

1. Pecuária mista: muitos municípios do topo (PA, TO) têm produtividade muito
   baixa e são de gado de corte, com o leite como subproduto. "Fechar a lacuna"
   ali significaria mudar o sistema, não o manejo. Medimos quanto do potencial
   vem desses municípios e o potencial sem eles.
2. SEEG: o SEEG atribui emissão de "gado de leite" sem relação direta com o
   leite produzido no município. Medimos quantos municípios têm intensidade
   implausível e quanto da emissão do SEEG está neles.
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_spec = importlib.util.spec_from_file_location("pares", Path("src/06_pares.py"))
pares = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pares)

PROC = Path("data/processed")
OUT = Path("resultados")
ANO = 2023
METAS = ["A_regiao_mediana", "A_regiao_p75", "A_regiao_p90"]


def carregar():
    p = pd.read_csv(PROC / "painel.csv", dtype={"cod": str})
    x = p[(p.ano == ANO) & (p.vacas_ordenhadas > 0) & (p.producao_leite > 0)].set_index("cod")
    evit = pd.read_csv(PROC / f"evitavel_municipio_{ANO}.csv", dtype={"cod": str}).set_index("cod")
    return x.join(evit[METAS].clip(lower=0), how="inner")


def pecuaria_mista(x):
    print("=== 1. Quanto do potencial vem de pecuária mista (leite como subproduto)? ===")
    x = x.copy()
    if "frac_vacas_rebanho" not in x:
        x["frac_vacas_rebanho"] = x.vacas_ordenhadas / x.efetivo_bovino
    q = x.frac_vacas_rebanho.quantile(0.25)
    criterios = {
        "produtividade < 500 L/vaca/ano": x.prod_l_vaca < 500,
        f"vacas ordenhadas < {q:.0%} do rebanho (25% mais baixos)": x.frac_vacas_rebanho < q,
    }
    criterios["qualquer um dos dois"] = criterios[list(criterios)[0]] | criterios[list(criterios)[1]]
    linhas = []
    for nome, m in criterios.items():
        linha = {"criterio": nome, "municipios": int(m.sum()),
                 "pct_leite": round(100 * x.producao_leite[m].sum() / x.producao_leite.sum(), 1)}
        for c in METAS:
            linha[f"pct_potencial_{c.split('_')[-1]}"] = round(100 * x[c][m].sum() / x[c].sum(), 1)
            linha[f"mil_t_sem_eles_{c.split('_')[-1]}"] = round(x[c][~m].sum() / 1000, 1)
        linhas.append(linha)
    tab = pd.DataFrame(linhas)
    print(tab.to_string(index=False))
    tab.to_csv(OUT / "tab_robustez_pecuaria_mista.csv", index=False)


def seeg(x):
    print("\n=== 2. Intensidade implausível no SEEG ===")
    d = x[x.emissao_enterica_leite > 0].copy()
    d["int_seeg"] = d.emissao_enterica_leite * 1e6 / (d.producao_leite * 1000)
    d["int_tier2"] = pares.ef_tier2(d.prod_l_vaca) * 1000 / d.prod_l_vaca
    teto = d.int_tier2.max()
    print(f"Maior intensidade possível pelo Tier 2 (município menos produtivo): {teto:.0f} g CH4/L")
    for lim in [300, 1000]:
        m = d.int_seeg > lim
        print(f"SEEG > {lim} g/L: {m.sum()} municípios | {100 * d.producao_leite[m].sum() / d.producao_leite.sum():.1f}% "
              f"do leite | {100 * d.emissao_enterica_leite[m].sum() / d.emissao_enterica_leite.sum():.1f}% "
              f"da emissão do SEEG")
    ok = d[d.int_seeg <= teto]
    n = int(0.1 * len(ok))
    t1, t2 = set(ok.int_tier2.nlargest(n).index), set(ok.int_seeg.nlargest(n).index)
    rho = ok.groupby("uf").apply(
        lambda g: spearmanr(g.int_tier2, g.int_seeg).correlation if len(g) > 10 else np.nan)
    print(f"Sem os implausíveis ({len(ok)} municípios): correlação dentro da UF {rho.median():.2f}; "
          f"sobreposição dos 10% mais intensos {100 * len(t1 & t2) / n:.0f}%")
    # o que mais explica a emissão do SEEG: vacas ordenhadas, leite ou rebanho total?
    for col in ["vacas_ordenhadas", "producao_leite", "efetivo_bovino"]:
        r = spearmanr(d[col], d.emissao_enterica_leite).correlation
        print(f"Spearman emissão SEEG x {col}: {r:.2f}")


def main():
    OUT.mkdir(exist_ok=True)
    x = carregar()
    pecuaria_mista(x)
    seeg(x)


if __name__ == "__main__":
    main()