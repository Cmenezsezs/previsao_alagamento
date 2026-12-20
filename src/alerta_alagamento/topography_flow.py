"""Módulo de Cálculo Multivariável e Álgebra Linear: relevo, gradiente e matriz de fluxo."""

from __future__ import annotations
from typing import Tuple
import numpy as np
from scipy import sparse


def gerar_relevo_sintetico_bairro(
    linhas: int = 24,
    colunas: int = 24,
    espacamento_m: float = 50.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gera um relevo urbano sintético (em metros) e mapa de impermeabilização [0, 1].

    Simula uma microbacia típica de bairro com encostas laterais e uma avenida
    rebaixada (vale/depressão) onde a água tende a se acumular em chuvas fortes.
    """
    rng = np.random.default_rng(seed)
    y = np.linspace(-1.0, 1.0, linhas)
    x = np.linspace(-1.0, 1.0, colunas)
    X, Y = np.meshgrid(x, y)

    # Encosta geral inclinada + vale central diagonal (corredor viário baixo) + bolsão de acúmulo
    encosta = 18.0 + 6.0 * (X**2) + 4.5 * (Y**2) + 2.5 * Y
    vale_avenida = -5.5 * np.exp(-((X - 0.15 * Y) ** 2) / 0.14)
    depressao_critica = -3.8 * np.exp(-(((X - 0.05) ** 2 + (Y + 0.35) ** 2) / 0.09))
    micro_ruido = rng.normal(0.0, 0.12, size=(linhas, colunas))

    elevacao_m = encosta + vale_avenida + depressao_critica + micro_ruido

    # Impermeabilização (asfalto mais denso ao longo da avenida central)
    impermeabilizacao = np.clip(
        0.45 + 0.45 * np.exp(-((X - 0.15 * Y) ** 2) / 0.25) + rng.normal(0.0, 0.05, size=(linhas, colunas)),
        0.15,
        0.98,
    )
    return elevacao_m, impermeabilizacao


def calcular_gradiente_topografico(
    elevacao_m: np.ndarray, espacamento_m: float = 50.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula ∂f/∂x, ∂f/∂y e a norma do gradiente ||∇f|| por diferenças finitas."""
    df_dy, df_dx = np.gradient(elevacao_m, espacamento_m, espacamento_m)
    norma = np.hypot(df_dx, df_dy)
    return df_dx, df_dy, norma


def identificar_bacias_acumulo(
    elevacao_m: np.ndarray, espacamento_m: float = 50.0
) -> np.ndarray:
    """Retorna o Laplaciano discreto ∇²f = f_xx + f_yy (valores positivos altos indicam concavidade/bacias)."""
    df_dy, df_dx = np.gradient(elevacao_m, espacamento_m, espacamento_m)
    d2f_dy2 = np.gradient(df_dy, espacamento_m, axis=0)
    d2f_dx2 = np.gradient(df_dx, espacamento_m, axis=1)
    return d2f_dx2 + d2f_dy2


def construir_matriz_fluxo(
    elevacao_m: np.ndarray, fracao_escoamento: float = 0.65
) -> sparse.csr_matrix:
    """Monta a matriz esparsa de transferência A (N x N) conservando massa (soma de cada coluna = 1).

    Cada célula transfere até `fracao_escoamento` da sua água para os vizinhos
    (vizinhança de 8 direções) estritamente mais baixos, proporcionalmente ao desnível.
    Células de mínimo local retêm 100% da água (A[j, j] = 1).
    """
    if not (0.0 < fracao_escoamento <= 1.0):
        raise ValueError("fracao_escoamento deve estar em (0, 1].")

    linhas, colunas = elevacao_m.shape
    n = linhas * colunas
    rows = []
    cols = []
    vals = []

    vizinhos_offset = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for r in range(linhas):
        for c in range(colunas):
            j = r * colunas + c
            z_j = elevacao_m[r, c]
            destinos = []
            pesos = []

            for dr, dc in vizinhos_offset:
                nr, nc = r + dr, c + dc
                if 0 <= nr < linhas and 0 <= nc < colunas:
                    desnivel = z_j - elevacao_m[nr, nc]
                    if desnivel > 0.0:
                        dist = np.hypot(dr, dc)
                        destinos.append(nr * colunas + nc)
                        pesos.append(desnivel / dist)

            if not destinos:
                # Mínimo local: água permanece na célula (ponto de acúmulo)
                rows.append(j)
                cols.append(j)
                vals.append(1.0)
            else:
                soma_pesos = float(sum(pesos))
                rows.append(j)
                cols.append(j)
                vals.append(1.0 - fracao_escoamento)
                for dest, peso in zip(destinos, pesos):
                    rows.append(dest)
                    cols.append(j)
                    vals.append(fracao_escoamento * (peso / soma_pesos))

    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))


def simular_escoamento(
    matriz_fluxo: sparse.csr_matrix,
    chuva_mm_passo: np.ndarray,
    impermeabilizacao: np.ndarray,
    drenagem_base_mm_passo: float = 1.8,
    saturacao_solo: float = 0.5,
    passos: int = 12,
) -> np.ndarray:
    """Simula a evolução da lâmina d'água: w_{t+1} = max(0, A w_t + b_t - d_t).

    Retorna
    -------
    np.ndarray
        Grade 2D com a lâmina d'água acumulada final (em mm equivalentes).
    """
    shape = impermeabilizacao.shape
    n = impermeabilizacao.size
    w = np.zeros(n, dtype=float)

    chuva_vec = np.broadcast_to(chuva_mm_passo, shape).ravel().astype(float)
    imp_vec = impermeabilizacao.ravel().astype(float)

    # Drenagem efetiva cai em áreas muito impermeáveis e quando o solo já está saturado
    capacidade_infiltracao = (1.0 - imp_vec) * (1.0 - 0.7 * saturacao_solo) * 3.0
    d_vec = drenagem_base_mm_passo + capacidade_infiltracao

    for _ in range(passos):
        w = np.maximum(0.0, matriz_fluxo.dot(w) + chuva_vec - d_vec)

    return w.reshape(shape)
