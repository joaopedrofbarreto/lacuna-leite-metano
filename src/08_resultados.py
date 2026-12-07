"""Tabelas e figuras dos resultados.

Definição principal: A (região imediata), meta p75.
Faixa de sensibilidade: A mediana (conservadora) a A p90 (teto), e C p75.

Saídas em resultados/:
- tab_potencial_uf.csv, tab_top_municipios.csv, tab_seeg_vs_tier2.csv
- fig1_validade.png, fig2_potencial.png, fig3_mapa_evitavel.png,
  fig4_seeg_vs_tier2.png
"""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr

_spec = importlib.util.spec_from_file_location("pares", Path("src/06_pares.py"))
pares = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pares)

PROC = Path("data/processed")
MALHA = Path("data/raw/malha_municipios.geojson")
OUT = Path("resultados")
ANO = 2023
PRINCIPAL = "A_regiao_p75"
CORES = {"A_regiao": "#0072B2", "B": "#E69F00", "C": "#009E73"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def cor(defin):
    """Cor pela família da definição: A, B (agrupamento) ou C (modelo)."""
    if defin.startswith("A"):
        return CORES["A_regiao"]
    if defin.startswith("B"):
        return CORES["B"]
    return CORES["C"]


def carregar():
    painel = pd.read_csv(PROC / "painel.csv", dtype={"cod": str})
    x = painel[(painel.ano == ANO) & (painel.vacas_ordenhadas > 0) &
               (painel.producao_leite > 0)].set_index("cod")
    evit = pd.read_csv(PROC / f"evitavel_municipio_{ANO}.csv", dtype={"cod": str}).set_index("cod")
    return x, evit


def tabelas(x, evit):
    print("=== Potencial (definição principal A p75 e faixa) ===")
    cols = ["A_regiao_mediana", PRINCIPAL, "A_regiao_p90", "C_modelo_p75"]
    d = evit[cols].clip(lower=0).join(x[["uf", "producao_leite", "vacas_ordenhadas"]
                                        + (["municipio"] if "municipio" in x else [])])
    total = d[cols].sum() / 1000
    print("Total Brasil (mil t CH4/ano):")
    print(total.round(1).to_string())

    uf = d.groupby("uf")[cols].sum().div(1000).round(1).sort_values(PRINCIPAL, ascending=False)
    uf.to_csv(OUT / "tab_potencial_uf.csv")
    print("\nTop 10 UFs (mil t):")
    print(uf.head(10).to_string())

    s = d[PRINCIPAL].sort_values(ascending=False)
    acum = s.cumsum() / s.sum()
    n50 = int((acum < 0.5).sum() + 1)
    print(f"\nMunicípios que somam 50% do potencial (A p75): {n50} de {len(s)}")
    top = d.loc[s.index[:30]].copy()
    top["t_ch4_evitavel"] = top[PRINCIPAL].round(0)
    top["prod_l_vaca"] = (top.producao_leite * 1000 / top.vacas_ordenhadas).round(0)
    keep = [c for c in ["municipio", "uf", "prod_l_vaca", "t_ch4_evitavel"] if c in top]
    top[keep].to_csv(OUT / "tab_top_municipios.csv")
    print("\nTop 10 municípios:")
    print(top[keep].head(10).to_string())


def seeg(x):
    print("\n=== Intensidade: SEEG (fator do estado) x Tier 2 com a produtividade do município ===")
    d = x.dropna(subset=["emissao_enterica_leite"]).copy()
    d = d[d.emissao_enterica_leite > 0]
    d["int_tier2"] = pares.ef_tier2(d.prod_l_vaca) * 1000 / d.prod_l_vaca      # g CH4/L
    d["int_seeg"] = d.emissao_enterica_leite * 1e6 / (d.producao_leite * 1000)  # g CH4/L
    rho = d.groupby("uf").apply(
        lambda g: spearmanr(g.int_tier2, g.int_seeg).correlation if len(g) > 10 else np.nan)
    print(f"Correlação de ranking dentro da UF (mediana entre UFs): {rho.median():.2f}")
    n = int(0.1 * len(d))
    t1 = set(d.int_tier2.nlargest(n).index)
    t2 = set(d.int_seeg.nlargest(n).index)
    print(f"Sobreposição dos 10% mais intensos: {100 * len(t1 & t2) / n:.0f}%")
    d["razao_seeg_tier2"] = d.int_seeg / d.int_tier2
    q = pd.qcut(d.prod_l_vaca, 5, labels=["Q1 (menor)", "Q2", "Q3", "Q4", "Q5 (maior)"])
    tab = d.groupby(q, observed=True).agg(
        prod_mediana=("prod_l_vaca", "median"), int_tier2=("int_tier2", "median"),
        int_seeg=("int_seeg", "median"), razao=("razao_seeg_tier2", "median")).round(2)
    print("\nPor faixa de produtividade (medianas, g CH4/L):")
    print(tab.to_string())
    tab.to_csv(OUT / "tab_seeg_vs_tier2.csv")
    return d


def fig_validade():
    t = pd.read_csv(PROC / "avaliacao_pares_q75.csv")
    t[["lo", "hi"]] = t.ic95.str.strip("[]").str.split(";", expand=True).astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    titulos = {"ganho_vs_Brasil": "Ganho em relação ao Brasil",
               "ganho_vs_propria_regiao": "Ganho em relação à própria região"}
    for ax, (res, g) in zip(axes, t.groupby("resultado", sort=False)):
        y = np.arange(len(g))[::-1]
        for yi, (_, r) in zip(y, g.iterrows()):
            ax.errorbar(r.rho, yi, xerr=[[r.rho - r.lo], [r.hi - r.rho]], fmt="o",
                        color=cor(r.definicao), ms=6, lw=2, capsize=0)
        ax.set_yticks(y, g.definicao)
        ax.set_title(titulos.get(res, res))
        ax.set_xlabel("Spearman: lacuna 2013-15 x ganho até 2021-23")
        ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_validade.png", dpi=200)
    plt.close(fig)


def fig_potencial():
    t = pd.read_csv(PROC / "potencial_pares.csv")
    metas = ["mediana", "p75", "p90"]
    defs = list(dict.fromkeys(t.definicao))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    w = 0.26
    for i, d in enumerate(defs):
        v = [t[(t.definicao == d) & (t.meta == m)].pct_ch4_evitavel.iloc[0] for m in metas]
        bars = ax.bar(np.arange(3) + (i - 1) * w, v, w - 0.03, color=cor(d), label=d)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(range(3), ["Mediana", "Percentil 75", "Percentil 90"])
    ax.set_ylabel("CH4 entérico evitável (%)")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_potencial.png", dpi=200)
    plt.close(fig)


def fig_mapa(evit):
    with open(MALHA, encoding="utf-8") as f:
        malha = json.load(f)
    polys, vals = [], []
    for feat in malha["features"]:
        cod = str(feat["properties"].get("codarea"))
        g = feat["geometry"]
        rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [p[0] for p in g["coordinates"]]
        v = evit[PRINCIPAL].get(cod, np.nan)
        for r in rings:
            polys.append(np.asarray(r)[:, :2])
            vals.append(v)
    vals = np.asarray(vals, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    sem = ~(vals > 1)                      # sem potencial ou sem dado
    ax.add_collection(PolyCollection([p for p, s in zip(polys, sem) if s],
                                     facecolor="#eeeeee", edgecolor="none"))
    pc = PolyCollection([p for p, s in zip(polys, sem) if not s], edgecolor="none",
                        cmap="Blues", norm=LogNorm(vmin=10, vmax=np.nanmax(vals)))
    pc.set_array(vals[~sem])
    ax.add_collection(pc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(pc, ax=ax, shrink=0.6)
    cb.set_label("CH4 evitável (t/ano), meta p75 da região imediata")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_mapa_evitavel.png", dpi=200)
    plt.close(fig)


def fig_seeg(d):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.scatter(d.int_tier2, d.int_seeg, s=4, alpha=.3, color="#0072B2", linewidths=0)
    lim = [min(d.int_tier2.min(), d.int_seeg.min()), max(d.int_tier2.max(), d.int_seeg.max())]
    ax.plot(lim, lim, color="#555555", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tier 2 com a produtividade do município (g CH4/L)")
    ax.set_ylabel("SEEG (g CH4/L)")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_seeg_vs_tier2.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    x, evit = carregar()
    tabelas(x, evit)
    d = seeg(x)
    fig_validade()
    fig_potencial()
    fig_mapa(evit)
    fig_seeg(d)
    print(f"\nFiguras e tabelas salvas em {OUT}/")


if __name__ == "__main__":
    main()