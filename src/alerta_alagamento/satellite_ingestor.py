"""Ingestão de dados abertos do satélite NOAA GOES-19 (AWS S3) e nowcasting simples."""

from __future__ import annotations
from typing import Tuple
import numpy as np


# Bounding box aproximado da Região Metropolitana de João Pessoa (PB)
BBOX_JOAO_PESSOA = {
    "lat_min": -7.30,
    "lat_max": -7.00,
    "lon_min": -35.00,
    "lon_max": -34.75,
}


def estimar_chuva_ir(temp_topo_nuvem_kelvin: np.ndarray) -> np.ndarray:
    """Proxy didático (estilo Hidroestimador) convertendo Temperatura de Brilho IR (K) em mm/h.

    Nuvens convectivas profundas (tempestades) possuem topos muito frios (< 240 K).
    """
    tb = np.asarray(temp_topo_nuvem_kelvin, dtype=float)
    # Abaixo de 245 K cresce exponencialmente a taxa estimada de precipitação
    taxa = np.where(
        tb < 245.0,
        1.1183e11 * np.exp(-0.036382 * (tb**1.2)),
        0.0,
    )
    return np.clip(taxa, 0.0, 120.0)


def gerar_sequencia_satelite_sintetica(
    quadros: int = 6,
    altura: int = 24,
    largura: int = 24,
    intensidade_tempestade: float = 1.0,
    seed: int = 7,
) -> np.ndarray:
    """Gera uma sequência sintética de quadros IR (K) simulando célula convectiva se movendo.

    Útil para testes offline e aulas práticas antes de conectar o bucket S3 do GOES-19.
    """
    rng = np.random.default_rng(seed)
    y = np.linspace(-1.0, 1.0, altura)
    x = np.linspace(-1.0, 1.0, largura)
    X, Y = np.meshgrid(x, y)

    sequencia = np.empty((quadros, altura, largura), dtype=float)
    for t in range(quadros):
        # Núcleo da tempestade se deslocando de leste (oceano) para oeste (continente)
        cx = 0.55 - 0.12 * t
        cy = -0.25 + 0.06 * t
        nucleo = np.exp(-(((X - cx) ** 2 + (Y - cy) ** 2) / 0.22))
        queda_temp = 75.0 * intensidade_tempestade * nucleo
        tb = 285.0 - queda_temp + rng.normal(0.0, 1.5, size=(altura, largura))
        sequencia[t] = np.clip(tb, 195.0, 300.0)

    return sequencia


def nowcast_linear_satelite(
    sequencia_chuva_mm_h: np.ndarray, passos_futuros: int = 3
) -> np.ndarray:
    """Extrapolação linear por mínimos quadrados pixel a pixel (baseline de nowcasting).

    Parâmetros
    ----------
    sequencia_chuva_mm_h : np.ndarray
        Tensor 3D (T, H, W) com taxa de chuva (mm/h) nos últimos T quadros de satélite.
    passos_futuros : int
        Quantos passos à frente prever (ex.: 3 passos de 10 min = 30 min).

    Retorna
    -------
    np.ndarray
        Grade 2D (H, W) com a taxa média prevista (mm/h) na janela futura.
    """
    seq = np.asarray(sequencia_chuva_mm_h, dtype=float)
    if seq.ndim != 3 or seq.shape[0] < 2:
        raise ValueError("sequencia_chuva_mm_h deve ter forma (T, H, W) com T >= 2.")

    T, H, W = seq.shape
    t_idx = np.arange(T, dtype=float)
    # Matriz de projeto para regressão linear via Mínimos Quadrados: y = a * t + b
    X_mat = np.column_stack([t_idx, np.ones(T)])
    Y_mat = seq.reshape(T, H * W)
    coef, _, _, _ = np.linalg.lstsq(X_mat, Y_mat, rcond=None)
    inclinacao, intercepto = coef[0], coef[1]

    t_fut = np.arange(T, T + passos_futuros, dtype=float)[:, None]
    previsoes = np.clip(t_fut * inclinacao[None, :] + intercepto[None, :], 0.0, 150.0)
    return previsoes.mean(axis=0).reshape(H, W)


def baixar_goes19_s3(
    ano: int,
    dia_juliano: int,
    hora_utc: int,
    canal: int = 13,
) -> Tuple[str, object]:
    """Exemplo real de acesso aberto ao bucket AWS S3 do satélite NOAA GOES-19 (sem conta AWS).

    Requer pacotes opcionais instalados: `pip install s3fs xarray netCDF4`.
    Retorna o caminho S3 encontrado e o Dataset `xarray` aberto.
    """
    try:
        import s3fs
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "Para baixar dados reais do GOES-19, instale: pip install s3fs xarray netCDF4"
        ) from exc

    fs = s3fs.S3FileSystem(anon=True)
    prefixo = f"noaa-goes19/ABI-L2-CMIPF/{ano}/{dia_juliano:03d}/{hora_utc:02d}/"
    arquivos = fs.glob(f"{prefixo}*M6C{canal:02d}_G19_*.nc")
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo GOES-19 encontrado em s3://{prefixo}")

    caminho_s3 = arquivos[-1]
    with fs.open(caminho_s3, "rb") as f:
        ds = xr.open_dataset(f).load()
    return f"s3://{caminho_s3}", ds
