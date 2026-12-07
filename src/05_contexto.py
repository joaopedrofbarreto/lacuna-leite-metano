"""Calcula o centróide (longitude, latitude) de cada município a partir da
malha municipal do IBGE (GeoJSON), para usar como variável de contexto."""
import json
from pathlib import Path
import pandas as pd

MALHA = Path("data/raw/malha_municipios.geojson")
SAIDA = Path("data/processed/contexto_geo.csv")


def anel_externo(geometria):
    """Devolve os pontos dos anéis externos de Polygon ou MultiPolygon."""
    tipo, coords = geometria["type"], geometria["coordinates"]
    if tipo == "Polygon":
        return coords[0]
    if tipo == "MultiPolygon":
        return [pt for poligono in coords for pt in poligono[0]]
    return []


def main():
    with open(MALHA, encoding="utf-8") as f:
        malha = json.load(f)
    linhas = []
    for feat in malha["features"]:
        props = feat.get("properties", {})
        cod = props.get("codarea") or props.get("CD_MUN") or props.get("id")
        pontos = anel_externo(feat["geometry"])
        if not cod or not pontos:
            continue
        lon = sum(p[0] for p in pontos) / len(pontos)
        lat = sum(p[1] for p in pontos) / len(pontos)
        linhas.append({"cod": str(cod), "lon": lon, "lat": lat})
    df = pd.DataFrame(linhas)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAIDA, index=False)
    print(f"Municípios com centróide: {len(df)}")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()