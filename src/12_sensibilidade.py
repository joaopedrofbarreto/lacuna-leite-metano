"""Análise de sensibilidade da equação Tier 2.

A conta de metano usa valores padrão (vaca de 450 kg, digestibilidade 60%, Ym 6,5%,
gordura do leite 3,8%). Aqui cada parâmetro varia dentro de uma faixa plausível,
um de cada vez e depois todos juntos nos extremos, e medimos o efeito sobre:
  - o metano total do leite em 2023 (comparável ao SEEG);
  - o metano evitável nas bacias leiteiras (região imediata, sem pecuária mista);
  - o metano evitável em % do total (a medida que o artigo usa para comparar).
Saídas: resultados/tab_sensibilidade.csv e resultados/fig5_sensibilidade.png
"""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("pares", Path("src/06_pares.py"))
pares = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pares)

OUT = Path("resultados")
ANO = 2023
PADRAO = {"peso": 450, "de": 60, "ym": 6.5, "gordura": 3.8}
FAIXAS = {  # (baixo, alto)
    "peso": (400, 500, "peso da vaca (kg)"),
    "de": (55, 65, "digestibilidade (%)"),
    "ym": (6.0, 7.0, "Ym: % da energia que vira metano"),
    "gordura": (3.5, 4.2, "gordura do leite (%)"),
}
METAS = {"mediana": 0.5, "p75": 0.75, "p90": 0.9}


def ef(prod, peso=450, de=60, ym=6.5, gordura=3.8):
    """kg CH4/vaca/ano, Tier 2 simplificado com parâmetros livres."""
    leite_dia = np.asarray(prod) * 1.03 / 305
    ne_m = 0.386 * peso ** 0.75
    ne_a = 0.17 * ne_m
    ne_l = leite_dia * (1.47 + 0.40 * gordura) * 305 / 365
    rem = 1.123 - 4.092e-3 * de + 1.126e-5 * de ** 2 - 25.4 / de
    ge = (ne_m + ne_a + ne_l) / rem / (de / 100)
    return ge * ym / 100 * 365 / 55.65


def dados():
    painel = pd.read_csv(pares.PAINEL, dtype={"cod": str})
    painel = painel[painel.cod_ri.notna()].sort_values(["cod", "ano"])
    painel[["populacao", "pib"]] = painel.groupby("cod")[["populacao", "pib"]].ffill()
    geo = pd.read_csv(pares.GEO, dtype={"cod": str})
    df = pares.montar_periodo(painel, geo, [ANO])
    p = painel[painel.ano == ANO].set_index("cod")
    frac = (p.vacas_ordenhadas / p.efetivo_bovino).reindex(df.index)
    df["mista"] = (df["prod"] < 500) | (frac < frac.quantile(0.25))
    for nome, q in METAS.items():
        df[f"meta_{nome}"] = np.maximum(df["prod"], pares.meta_grupo(df, "cod_ri", q))
    return df


def calcular(df, prm):
    base = df.vacas * ef(df["prod"], **prm) / 1000
    out = {"mt_total": base.sum() / 1e6}
    leiteiras = ~df.mista
    for nome in METAS:
        pm = df[f"meta_{nome}"]
        evit = base - df.leite * 1000 / pm * ef(pm, **prm) / 1000
        out[f"mil_t_{nome}"] = evit[leiteiras].sum() / 1000
        out[f"pct_{nome}"] = 100 * evit[leiteiras].sum() / base[leiteiras].sum()
    return out


def main():
    OUT.mkdir(exist_ok=True)
    df = dados()
    cenarios = [("padrão", "", dict(PADRAO))]
    for k, (lo, hi, rot) in FAIXAS.items():
        for v, lado in ((lo, "baixo"), (hi, "alto")):
            cenarios.append((f"{rot} = {v}", lado, {**PADRAO, k: v}))
    # extremos combinados: tudo que reduz a emissão / tudo que aumenta
    cenarios.append(("todos no extremo de menor emissão", "combinado",
                     {"peso": 400, "de": 65, "ym": 6.0, "gordura": 3.5}))
    cenarios.append(("todos no extremo de maior emissão", "combinado",
                     {"peso": 500, "de": 55, "ym": 7.0, "gordura": 4.2}))
    linhas = [{"cenario": n, "lado": l, **calcular(df, prm)} for n, l, prm in cenarios]
    tab = pd.DataFrame(linhas)
    ref = tab.iloc[0]
    for c in ["mt_total", "mil_t_p75"]:
        tab[f"var_{c}_%"] = 100 * (tab[c] / ref[c] - 1)
    tab = tab.round(2)
    print(tab.to_string(index=False))
    tab.to_csv(OUT / "tab_sensibilidade.csv", index=False)

    # figura: variação do potencial (p75) em cada cenário, um de cada vez
    um = tab[tab.lado.isin(["baixo", "alto"])].copy()
    um["param"] = um.cenario.str.split(" = ").str[0]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    params = list(dict.fromkeys(um.param))
    for i, p in enumerate(params):
        rs = um[um.param == p]
        if rs["var_mil_t_p75_%"].abs().max() < 0.05:
            vals = " e ".join(r.cenario.split(" = ")[1] for _, r in rs.iterrows())
            ax.text(0.6, i, f"{vals}: não muda", va="center", fontsize=8)
            continue
        for _, r in rs.iterrows():
            v = r["var_mil_t_p75_%"]
            ax.barh(i, v, color="#0072B2" if r.lado == "baixo" else "#E69F00", height=0.55,
                    label="valor baixo da faixa" if r.lado == "baixo" else "valor alto da faixa")
            ax.text(v + (0.6 if v >= 0 else -0.6), i, f"{r.cenario.split(' = ')[1]}: {v:+.0f}%",
                    va="center", ha="left" if v >= 0 else "right", fontsize=8)
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    ax.axvline(0, color="#444", lw=1)
    ax.set_yticks(range(len(params)), params)
    ax.set_ylim(len(params) - 0.5, -0.5)
    ax.set_xlabel("variação do metano evitável (meta p75, bacias leiteiras) em relação ao padrão, %")
    lim = max(10, um["var_mil_t_p75_%"].abs().max() * 1.35)
    ax.set_xlim(-lim, lim)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_sensibilidade.png", dpi=200)
    print(f"\nfaixa do potencial (p75): {tab.mil_t_p75.min():.0f} a {tab.mil_t_p75.max():.0f} mil t; "
          f"em % do metano das bacias: {tab.pct_p75.min():.1f} a {tab.pct_p75.max():.1f}%")


if __name__ == "__main__":
    main()