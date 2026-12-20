"""Pacote Alerta de Alagamento Antecipado — Projeto Integrador UFPB."""

from .calculus_rain import (
    indice_saturacao_solo,
    integrar_simpson,
    integrar_trapezios,
)
from .topography_flow import (
    calcular_gradiente_topografico,
    construir_matriz_fluxo,
    gerar_relevo_sintetico_bairro,
    identificar_bacias_acumulo,
    simular_escoamento,
)
from .satellite_ingestor import (
    estimar_chuva_ir,
    gerar_sequencia_satelite_sintetica,
    nowcast_linear_satelite,
)
from .ai_model import (
    MLPAlagamento,
    avaliar_metricas_estatisticas,
    gerar_alertas_por_trecho,
)

__all__ = [
    "integrar_trapezios",
    "integrar_simpson",
    "indice_saturacao_solo",
    "gerar_relevo_sintetico_bairro",
    "calcular_gradiente_topografico",
    "identificar_bacias_acumulo",
    "construir_matriz_fluxo",
    "simular_escoamento",
    "estimar_chuva_ir",
    "gerar_sequencia_satelite_sintetica",
    "nowcast_linear_satelite",
    "MLPAlagamento",
    "avaliar_metricas_estatisticas",
    "gerar_alertas_por_trecho",
]
