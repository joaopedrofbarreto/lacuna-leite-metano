"""Monta o painel município x ano com produtividade e região imediata."""
from pathlib import Path
import numpy as np
import pandas as pd

OBS = Path("data/silver/observacoes.csv")
LOC = Path("data/raw/localidades.csv")
SAIDA = Path("data/processed/painel.csv")


def main():
    obs = pd.read_csv(OBS, dtype={"cod": str}, low_memory=False)
    # usa só valores existentes ("zero" é zero real do IBGE)
    ok = obs[obs["status"].isin(["valor", "zero"])]
    painel = (ok.pivot_table(index=["cod", "ano"], columns="indicador",
                             values="valor")
                .reset_index())

    # a área só existe em 2010: repete para todos os anos do município
    if "area" in painel:
        painel["area"] = painel.groupby("cod")["area"].transform("max")

    loc = pd.read_csv(LOC, dtype={"cod": str})
    painel = painel.merge(loc, on="cod", how="left")

    vacas = painel["vacas_ordenhadas"]
    painel["prod_l_vaca"] = np.where(
        vacas > 0, painel["producao_leite"] * 1000 / vacas, np.nan)
    painel["frac_vacas_rebanho"] = np.where(
        painel["efetivo_bovino"] > 0, vacas / painel["efetivo_bovino"], np.nan)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    painel.to_csv(SAIDA, index=False)
    print(f"Painel: {painel.shape[0]} linhas x {painel.shape[1]} colunas")
    print(f"Anos: {painel.ano.min()} a {painel.ano.max()}")
    print(f"Linhas sem região imediata: {painel.cod_ri.isna().sum()}")
    print(f"Linhas com produtividade: {painel.prod_l_vaca.notna().sum()}")


if __name__ == "__main__":
    main()