"""Serviço em Camadas (Brasil inteiro):
- Camada 1: Avisos Oficiais INMET + Open-Meteo (24h passadas + 24h futuras) + Umidade do Solo.
- Camada 2: Relevo Real Copernicus DEM (9x9) + Gradiente -∇f + Matriz Esparsa de Fluxo A.
- Camada 3: IA Híbrida (MLP NumPy) + Fusão com Severidade Oficial do INMET.
"""

from __future__ import annotations
from typing import Any, Dict, Optional
import numpy as np

from .calculus_rain import indice_saturacao_solo, integrar_simpson, integrar_trapezios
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
from .ai_model import MLPAlagamento, avaliar_metricas_estatisticas, gerar_alertas_por_trecho
from .inmet_alerts import buscar_avisos_oficiais_inmet
from .realtime_feeds import (
    buscar_grade_relevo_real,
    buscar_meteorologia_tempo_real,
    estimar_impermeabilizacao_e_drenagem,
    geocodificar_endereco,
    geocodificar_reverso_gps,
    gerar_diagnostico_topografico,
)


class MotorAlertaService:
    def __init__(self) -> None:
        self.mlp, self.metricas_validacao = self._treinar_mlp()

    def _treinar_mlp(self):
        elev, imp = gerar_relevo_sintetico_bairro(20, 20, espacamento_m=100.0, seed=42)
        _, _, norma_grad = calcular_gradiente_topografico(elev, espacamento_m=100.0)
        lap = identificar_bacias_acumulo(elev, espacamento_m=100.0)
        A = construir_matriz_fluxo(elev, fracao_escoamento=0.65)

        rng = np.random.default_rng(123)
        X_list, y_list = [], []
        for i in range(24):
            intensidade = rng.uniform(0.55, 1.45)
            saturacao = rng.uniform(0.15, 0.95)
            seq_ir = gerar_sequencia_satelite_sintetica(
                quadros=6, altura=20, largura=20, intensidade_tempestade=intensidade, seed=123 + i
            )
            chuva_prev = nowcast_linear_satelite(estimar_chuva_ir(seq_ir), passos_futuros=3)
            lamina = simular_escoamento(A, chuva_prev / 6.0, imp, saturacao_solo=saturacao, passos=12)
            feats = np.column_stack([
                chuva_prev.ravel(),
                np.full(elev.size, saturacao),
                lamina.ravel(),
                norma_grad.ravel(),
                lap.ravel(),
                imp.ravel(),
            ])
            logit = 0.22 * (lamina.ravel() - 18.0) + 1.8 * (imp.ravel() - 0.55)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))
            y_bin = (rng.random(elev.size) < prob).astype(int)
            X_list.append(feats)
            y_list.append(y_bin)

        X_all, y_all = np.vstack(X_list), np.concatenate(y_list)
        corte = int(0.8 * X_all.shape[0])
        mlp = MLPAlagamento(n_features=X_all.shape[1], n_hidden=16, lr=0.25, reg_l2=1e-3, seed=42)
        mlp.fit(X_all[:corte], y_all[:corte], epocas=500)
        metricas = avaliar_metricas_estatisticas(y_all[corte:], mlp.predict_proba(X_all[corte:]), limiar=0.5)
        return mlp, metricas

    def avaliar_localizacao(
        self,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        endereco: Optional[str] = None,
        chuva_override_mm_h: Optional[float] = None,
    ) -> Dict[str, Any]:
        if endereco and (lat is None or lon is None):
            local_info = geocodificar_endereco(endereco)
            lat, lon = local_info["lat"], local_info["lon"]
        elif lat is not None and lon is not None:
            local_info = geocodificar_reverso_gps(lat, lon)
        else:
            lat, lon = -7.1397, -34.8453
            local_info = {
                "lat": lat, "lon": lon,
                "nome_exibicao": "Campus I - UFPB, Castelo Branco, João Pessoa, Paraíba",
                "rua": "Cidade Universitária", "bairro": "Castelo Branco",
                "cidade": "João Pessoa", "estado": "Paraíba", "uf": "PB",
                "classe_osm": "place", "tipo_osm": "suburb",
            }

        # CAMADA 1A: Avisos Oficiais do INMET (Brasil inteiro)
        inmet = buscar_avisos_oficiais_inmet(
            cidade=local_info.get("cidade", ""),
            estado_ou_uf=local_info.get("uf") or local_info.get("estado", ""),
        )

        # CAMADA 1B: Meteorologia Open-Meteo (24h passadas + 24h futuras)
        try:
            meteo = buscar_meteorologia_tempo_real(lat, lon)
            passadas_24h = np.array(meteo["chuva_passada_24h_mm_h"], dtype=float)
            futuras_24h = np.array(meteo["chuva_prevista_24h_mm_h"], dtype=float)
            vol_24h_pass = integrar_trapezios(passadas_24h, dt_horas=1.0) if passadas_24h.size >= 2 else 0.0
            vol_24h_fut = integrar_simpson(futuras_24h, dt_horas=1.0) if futuras_24h.size >= 3 else float(np.sum(futuras_24h))
            sat_chuva = indice_saturacao_solo(passadas_24h, dt_horas=1.0) if passadas_24h.size >= 2 else 0.25
            saturacao_auto = float(np.clip(0.55 * meteo["saturacao_solo_real"] + 0.45 * sat_chuva, 0.05, 1.0))
            chuva_pico = float(meteo["chuva_pico_24h_mm_h"])
            hora_pico = meteo["horario_pico_24h"]
            serie_fut_24h = meteo["chuva_prevista_24h_mm_h"]
            horarios_fut_24h = meteo["horarios_futuros_24h"]
            dados_meteo_reais = True
        except Exception:
            meteo = {"fonte": "Fallback Offline (sem internet)"}
            vol_24h_pass, vol_24h_fut = 18.0, 24.0
            saturacao_auto = 0.55
            chuva_pico, hora_pico = 25.0, "--:--"
            serie_fut_24h, horarios_fut_24h = [0.0] * 24, [f"{h:02d}:00" for h in range(24)]
            dados_meteo_reais = False

        if chuva_override_mm_h is not None:
            chuva_pico = max(0.0, float(chuva_override_mm_h))

        # CAMADA 2: Relevo Real Copernicus DEM (9x9) + Gradiente -∇f + Matriz A
        passo_m = 120.0
        try:
            elevacao_m, lats_eixo, lons_eixo = buscar_grade_relevo_real(lat, lon, tamanho=9, passo_m=passo_m)
            relevo_real = True
        except Exception:
            elevacao_m, _ = gerar_relevo_sintetico_bairro(9, 9, espacamento_m=passo_m, seed=42)
            lats_eixo = [round(lat + (r - 4) * 0.001, 6) for r in range(9)]
            lons_eixo = [round(lon + (c - 4) * 0.001, 6) for c in range(9)]
            relevo_real = False

        imp_grid, drenagem_auto, limiar_auto = estimar_impermeabilizacao_e_drenagem(
            local_info, elevacao_m, saturacao_auto
        )
        df_dx, df_dy, norma_grad = calcular_gradiente_topografico(elevacao_m, espacamento_m=passo_m)
        laplaciano = identificar_bacias_acumulo(elevacao_m, espacamento_m=passo_m)
        diag_topo = gerar_diagnostico_topografico(elevacao_m, df_dx, df_dy)
        matriz_A = construir_matriz_fluxo(elevacao_m, fracao_escoamento=0.65)

        # Se há aviso oficial do INMET de tempestade/chuvas intensas, garante que o pico físico
        # considere ao menos a intensidade mínima típica do aviso oficial
        peso_inmet = float(inmet.get("peso_risco_chuva_max", 0.0))
        chuva_efetiva = max(chuva_pico, 35.0 if peso_inmet >= 0.30 else (20.0 if peso_inmet >= 0.15 else 0.0))
        chuva_grid = np.full_like(elevacao_m, chuva_efetiva)

        lamina = simular_escoamento(
            matriz_fluxo=matriz_A,
            chuva_mm_passo=chuva_grid / 6.0,
            impermeabilizacao=imp_grid,
            drenagem_base_mm_passo=drenagem_auto,
            saturacao_solo=saturacao_auto,
            passos=12,
        )

        # CAMADA 3: IA Híbrida (MLP NumPy) + Fusão com Aviso Oficial INMET
        X_atual = np.column_stack([
            chuva_grid.ravel(),
            np.full(elevacao_m.size, saturacao_auto),
            lamina.ravel(),
            norma_grad.ravel(),
            laplaciano.ravel(),
            imp_grid.ravel(),
        ])
        proba_ia = self.mlp.predict_proba(X_atual).reshape(elevacao_m.shape)
        # Eleva a probabilidade nos pontos baixos quando há aviso oficial de chuva do INMET
        z_fator = (elevacao_m.max() - elevacao_m) / max(1e-3, elevacao_m.max() - elevacao_m.min())
        proba_grid = np.clip(proba_ia + peso_inmet * (0.4 + 0.6 * z_fator), 0.0, 0.99)

        meio = elevacao_m.shape[0] // 2
        prob_usuario = float(proba_grid[meio, meio])
        prob_entorno = float(proba_grid.max())

        relatorio = gerar_alertas_por_trecho(
            proba_grid,
            limiar_atencao=max(0.25, limiar_auto - 0.30),
            limiar_alerta=limiar_auto,
            nome_bairro=local_info["nome_exibicao"],
        )

        if prob_usuario >= limiar_auto or prob_entorno >= limiar_auto + 0.1 or peso_inmet >= 0.30:
            status_final = "ALERTA_VERMELHO"
            recomendacao = "Alto risco de alagamento nas próximas 24h (física + INMET). Evite vias baixas e áreas próximas a córregos."
        elif prob_usuario >= limiar_auto - 0.30 or prob_entorno >= limiar_auto - 0.20 or peso_inmet >= 0.15:
            status_final = "ATENCAO_AMARELO"
            recomendacao = "Atenção: há previsão de chuva/aviso do INMET com possibilidade de acúmulo nos pontos mais baixos."
        else:
            status_final = "NORMAL"
            recomendacao = "Sem indício relevante de alagamento neste local nas próximas 24 horas."

        return {
            "local": local_info,
            "camada_1_inmet": inmet,
            "camada_1_meteorologia": {
                "fonte": meteo.get("fonte", "Open-Meteo"),
                "dados_reais": dados_meteo_reais,
                "chuva_acumulada_24h_passadas_mm": round(vol_24h_pass, 2),
                "chuva_prevista_24h_futuras_mm": round(vol_24h_fut, 2),
                "chuva_pico_24h_mm_h": round(chuva_pico, 2),
                "horario_pico_24h": hora_pico,
                "serie_horaria_24h_mm": [round(float(x), 2) for x in serie_fut_24h],
                "horarios_24h": horarios_fut_24h,
            },
            "camada_2_topografia": {
                "relevo_copernicus_dem_real": relevo_real,
                **diag_topo,
            },
            "camada_3_ia_e_alerta": {
                "status": status_final,
                "probabilidade_no_seu_ponto": round(prob_usuario, 4),
                "probabilidade_maxima_entorno": round(prob_entorno, 4),
                "recomendacao": recomendacao,
                "saturacao_solo_calculada": round(saturacao_auto, 3),
                "drenagem_estimada_mm_10min": drenagem_auto,
                "limiar_alerta_theta": limiar_auto,
                "metricas_validacao_ia": self.metricas_validacao,
            },
            "grade": {
                "linhas": elevacao_m.shape[0],
                "colunas": elevacao_m.shape[1],
                "lats": lats_eixo,
                "lons": lons_eixo,
                "elevacao_m": np.round(elevacao_m, 2).tolist(),
                "df_dx": np.round(df_dx, 4).tolist(),
                "df_dy": np.round(df_dy, 4).tolist(),
                "lamina_mm": np.round(lamina, 2).tolist(),
                "probabilidade": np.round(proba_grid, 4).tolist(),
            },
        }


_SERVICO_SINGLETON: Optional[MotorAlertaService] = None


def obter_servico() -> MotorAlertaService:
    global _SERVICO_SINGLETON
    if _SERVICO_SINGLETON is None:
        _SERVICO_SINGLETON = MotorAlertaService()
    return _SERVICO_SINGLETON
