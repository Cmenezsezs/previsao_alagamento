"""Módulo de Cálculo Integral: acúmulo de chuva e saturação do solo."""

from __future__ import annotations
import numpy as np


def integrar_trapezios(taxas_mm_h: np.ndarray, dt_horas: float) -> float:
    """Integra numericamente a taxa de chuva r(t) (mm/h) pela Regra dos Trapézios.

    Parâmetros
    ----------
    taxas_mm_h : np.ndarray
        Série temporal de intensidade de precipitação em mm/h.
    dt_horas : float
        Intervalo entre amostras consecutivas em horas (ex.: 0.5 para 30 min).

    Retorna
    -------
    float
        Volume acumulado de chuva em milímetros (mm).
    """
    y = np.asarray(taxas_mm_h, dtype=float)
    if y.size < 2:
        raise ValueError("São necessários ao menos 2 pontos para integrar.")
    if dt_horas <= 0:
        raise ValueError("dt_horas deve ser estritamente positivo.")
    return float(0.5 * dt_horas * (y[0] + 2.0 * np.sum(y[1:-1]) + y[-1]))


def integrar_simpson(taxas_mm_h: np.ndarray, dt_horas: float) -> float:
    """Integra r(t) (mm/h) pela Regra de Simpson 1/3 (fallback trapezoidal no último subintervalo se n for ímpar).

    Parâmetros
    ----------
    taxas_mm_h : np.ndarray
        Série temporal de intensidade de precipitação em mm/h.
    dt_horas : float
        Intervalo entre amostras consecutivas em horas.

    Retorna
    -------
    float
        Volume acumulado de chuva em milímetros (mm).
    """
    y = np.asarray(taxas_mm_h, dtype=float)
    n = y.size - 1
    if n < 2:
        raise ValueError("A Regra de Simpson requer ao menos 3 pontos.")
    if dt_horas <= 0:
        raise ValueError("dt_horas deve ser estritamente positivo.")

    if n % 2 == 0:
        return float(
            (dt_horas / 3.0)
            * (y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]) + y[-1])
        )
    # Caso n seja ímpar: Simpson até o penúltimo ponto + Trapézio no último subintervalo
    simp = (dt_horas / 3.0) * (
        y[0] + 4.0 * np.sum(y[1:-2:2]) + 2.0 * np.sum(y[2:-3:2]) + y[-2]
    )
    trap_final = 0.5 * dt_horas * (y[-2] + y[-1])
    return float(simp + trap_final)


def indice_saturacao_solo(
    taxas_passadas_mm_h: np.ndarray,
    dt_horas: float,
    taxa_decaimento_h: float = 0.08,
    capacidade_ref_mm: float = 80.0,
) -> float:
    """Calcula um índice normalizado [0, 1] de saturação do solo a partir da chuva recente.

    Usa a integral ponderada S = ∫ r(tau) * exp(-lambda * (t_final - tau)) dtau.
    """
    y = np.asarray(taxas_passadas_mm_h, dtype=float)
    if y.size < 2:
        return 0.0
    n = y.size
    tempos_atras = np.arange(n - 1, -1, -1, dtype=float) * dt_horas
    pesos = np.exp(-taxa_decaimento_h * tempos_atras)
    chuva_efetiva_mm = integrar_trapezios(y * pesos, dt_horas)
    return float(np.clip(chuva_efetiva_mm / capacidade_ref_mm, 0.0, 1.0))
