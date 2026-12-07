"""Baixa o cadastro de municípios do IBGE com a hierarquia territorial."""
from pathlib import Path
import pandas as pd
import requests

URL = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
SAIDA = Path("data/raw/localidades.csv")


def main():
    resp = requests.get(URL, timeout=60)
    resp.raise_for_status()
    linhas = []
    for m in resp.json():
        ri = m.get("regiao-imediata") or {}
        rint = ri.get("regiao-intermediaria") or {}
        uf = rint.get("UF") or {}
        linhas.append({
            "cod": str(m["id"]),
            "municipio": m["nome"],
            "cod_ri": ri.get("id"),
            "regiao_imediata": ri.get("nome"),
            "cod_rint": rint.get("id"),
            "regiao_intermediaria": rint.get("nome"),
            "uf": uf.get("sigla"),
            "regiao": (uf.get("regiao") or {}).get("sigla"),
        })
    df = pd.DataFrame(linhas)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDA, index=False)
    print(f"Municípios: {len(df)}")
    print(f"Regiões imediatas: {df.cod_ri.nunique()}")
    print(f"Sem região imediata: {df.cod_ri.isna().sum()}")


if __name__ == "__main__":
    main()