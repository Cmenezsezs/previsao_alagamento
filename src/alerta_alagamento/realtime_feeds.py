"""Camada 1 e 2 — Conectores de dados reais em tempo real para todo o Brasil (sem chave de API):
1. Geocodificação com suporte a formatos brasileiros (São Paulo-SP, Arapiraca/AL, ruas e GPS).
2. Meteorologia Open-Meteo em janela completa: 24h passadas + 24h futuras + umidade real do solo.
3. Grade 9x9 de relevo real (Copernicus DEM) + diagnóstico topográfico automático.
"""

from __future__ import annotations
import json
import math
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Tuple
import numpy as np

from .inmet_alerts import normalizar_texto, resolver_uf

USER_AGENT = "AlertaAlagamentoUFPB/4.0 (Projeto Integrador UFPB)"

ESTADOS_BR = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
    "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão",
    "MT": "Mato Grosso", "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará",
    "PB": "Paraíba", "PR": "Paraná", "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte", "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima",
    "SC": "Santa Catarina", "SP": "São Paulo", "SE": "Sergipe", "TO": "Tocantins",
}


def _get_json(url: str, timeout_s: float = 10.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extrair_termo_e_uf(consulta: str) -> Tuple[str, str]:
    """Separa sufixos brasileiros como 'São Paulo-SP', 'João Pessoa - PB' ou 'Arapiraca/AL'."""
    q = consulta.strip()
    m = re.search(r"(?:\s*[-/,]\s*|\s+)([A-Za-z]{2})$", q)
    if m and m.group(1).upper() in ESTADOS_BR:
        return q[: m.start()].strip(), ESTADOS_BR[m.group(1).upper()]
    return q, ""


def geocodificar_endereco(consulta: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Converte rua, bairro ou cidade de qualquer região do Brasil em (lat, lon) + UF."""
    q_limpo, estado_alvo = extrair_termo_e_uf(consulta)
    q = q_limpo or consulta.strip()
    if not q:
        raise ValueError("Informe uma rua, bairro ou cidade.")

    partes = [p.strip() for p in re.split(r"[,/\-]", q) if p.strip()]

    def _tentar_open_meteo(termo: str) -> Dict[str, Any] | None:
        if len(termo) < 2:
            return None
        try:
            om_params = urllib.parse.urlencode({"name": termo, "count": 10, "language": "pt", "format": "json"})
            om_data = _get_json(f"https://geocoding-api.open-meteo.com/v1/search?{om_params}", timeout_s)
            results = om_data.get("results") or []
            if not results:
                return None
            escolhido = None
            if estado_alvo:
                alvo_norm = normalizar_texto(estado_alvo)
                for r in results:
                    if r.get("country_code") == "BR" and normalizar_texto(r.get("admin1", "")) == alvo_norm:
                        escolhido = r
                        break
            if not escolhido:
                br = [r for r in results if r.get("country_code") == "BR"]
                escolhido = br[0] if br else results[0]
            estado_nome = escolhido.get("admin1", estado_alvo)
            nome_parts = [escolhido.get("name", termo), estado_nome, escolhido.get("country", "")]
            return {
                "lat": float(escolhido["latitude"]),
                "lon": float(escolhido["longitude"]),
                "nome_exibicao": ", ".join(x for x in nome_parts if x),
                "rua": "",
                "bairro": "",
                "cidade": escolhido.get("name", termo),
                "estado": estado_nome,
                "uf": resolver_uf(estado_nome),
                "classe_osm": "place",
                "tipo_osm": "city",
            }
        except Exception:
            return None

    if len(partes) == 1:
        res = _tentar_open_meteo(q)
        if res:
            return res

    # Nominatim (OSM) para endereços detalhados com rua/bairro
    try:
        params = urllib.parse.urlencode(
            {"q": consulta.strip(), "format": "json", "limit": 1, "addressdetails": 1, "accept-language": "pt-BR"}
        )
        data = _get_json(f"https://nominatim.openstreetmap.org/search?{params}", timeout_s)
        if data:
            item = data[0]
            addr = item.get("address", {})
            estado_nome = addr.get("state") or estado_alvo
            return {
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "nome_exibicao": item.get("display_name", consulta),
                "rua": addr.get("road") or addr.get("pedestrian") or "",
                "bairro": addr.get("suburb") or addr.get("neighbourhood") or addr.get("city_district") or "",
                "cidade": addr.get("city") or addr.get("town") or addr.get("municipality") or "",
                "estado": estado_nome,
                "uf": resolver_uf(estado_nome),
                "classe_osm": item.get("class", "place"),
                "tipo_osm": item.get("type", "suburb"),
            }
    except Exception:
        pass

    for candidato in reversed(partes):
        res = _tentar_open_meteo(candidato)
        if res:
            return res

    raise LookupError(f"Local não encontrado: '{consulta}'. Tente informar a cidade e o estado (ex.: Arapiraca-AL).")


def geocodificar_reverso_gps(lat: float, lon: float, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Identifica cidade, bairro e UF a partir de coordenadas GPS (lat, lon)."""
    try:
        params = urllib.parse.urlencode(
            {"latitude": f"{lat:.6f}", "longitude": f"{lon:.6f}", "localityLanguage": "pt"}
        )
        j = _get_json(f"https://api.bigdatacloud.net/data/reverse-geocode-client?{params}", timeout_s)
        cidade = j.get("city") or j.get("locality") or ""
        estado = j.get("principalSubdivision") or ""
        partes = [p for p in [j.get("locality"), cidade, estado, j.get("countryName")] if p]
        unicas = list(dict.fromkeys(partes))
        return {
            "lat": float(lat),
            "lon": float(lon),
            "nome_exibicao": ", ".join(unicas) if unicas else f"GPS ({lat:.4f}, {lon:.4f})",
            "rua": "",
            "bairro": j.get("locality") or "",
            "cidade": cidade,
            "estado": estado,
            "uf": resolver_uf(estado),
            "classe_osm": "place",
            "tipo_osm": "suburb",
        }
    except Exception:
        return {
            "lat": float(lat), "lon": float(lon),
            "nome_exibicao": f"Localização GPS ({lat:.4f}, {lon:.4f})",
            "rua": "", "bairro": "", "cidade": "", "estado": "", "uf": "",
            "classe_osm": "place", "tipo_osm": "suburb",
        }


def buscar_meteorologia_tempo_real(lat: float, lon: float, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Busca precipitação real nas últimas 24h + previsão completa das próximas 24h + umidade do solo."""
    params = urllib.parse.urlencode(
        {
            "latitude": f"{lat:.5f}",
            "longitude": f"{lon:.5f}",
            "hourly": "precipitation,rain,soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm",
            "past_hours": 24,
            "forecast_hours": 24,
            "timezone": "auto",
        }
    )
    data = _get_json(f"https://api.open-meteo.com/v1/forecast?{params}", timeout_s)
    hourly = data.get("hourly", {})

    horarios = hourly.get("time", [])
    chuva_h = [float(v or 0.0) for v in hourly.get("precipitation", [])]
    sm0 = [float(v or 0.25) for v in hourly.get("soil_moisture_0_to_1cm", [])]
    sm1 = [float(v or 0.25) for v in hourly.get("soil_moisture_1_to_3cm", [])]
    sm3 = [float(v or 0.25) for v in hourly.get("soil_moisture_3_to_9cm", [])]

    n_pass = min(24, len(chuva_h))
    passadas_24h = chuva_h[:n_pass]
    futuras_24h = chuva_h[n_pass : n_pass + 24]
    horarios_fut_24h = horarios[n_pass : n_pass + 24]

    idx_agora = max(0, n_pass - 1)
    umidade_vol = (
        0.5 * (sm0[idx_agora] if idx_agora < len(sm0) else 0.25)
        + 0.3 * (sm1[idx_agora] if idx_agora < len(sm1) else 0.25)
        + 0.2 * (sm3[idx_agora] if idx_agora < len(sm3) else 0.25)
    )
    saturacao_sensor = float(np.clip(umidade_vol / 0.48, 0.05, 1.0))

    if futuras_24h:
        idx_pico = int(np.argmax(futuras_24h))
        pico_24h = float(futuras_24h[idx_pico])
        hora_pico = horarios_fut_24h[idx_pico][-5:] if idx_pico < len(horarios_fut_24h) else "--:--"
    else:
        pico_24h, hora_pico = 0.0, "--:--"

    return {
        "fonte": "Open-Meteo (Janela 24h Passadas + 24h Futuras)",
        "timezone": data.get("timezone", "America/Fortaleza"),
        "horarios_futuros_24h": [h[-5:] for h in horarios_fut_24h],
        "chuva_passada_24h_mm_h": passadas_24h,
        "chuva_prevista_24h_mm_h": futuras_24h,
        "chuva_pico_24h_mm_h": round(pico_24h, 2),
        "horario_pico_24h": hora_pico,
        "umidade_solo_m3_m3": round(umidade_vol, 3),
        "saturacao_solo_real": round(saturacao_sensor, 3),
    }


def buscar_grade_relevo_real(
    lat: float, lon: float, tamanho: int = 9, passo_m: float = 120.0, timeout_s: float = 10.0
) -> Tuple[np.ndarray, List[float], List[float]]:
    """Busca grade 9x9 real de elevação (Copernicus DEM) cobrindo ~1 km x 1 km ao redor do ponto."""
    meio = tamanho // 2
    dlat = passo_m / 111320.0
    dlon = passo_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))

    lats_eixo = [round(lat + (r - meio) * dlat, 6) for r in range(tamanho)]
    lons_eixo = [round(lon + (c - meio) * dlon, 6) for c in range(tamanho)]
    lats_flat = [f"{lt:.6f}" for lt in lats_eixo for _ in lons_eixo]
    lons_flat = [f"{ln:.6f}" for _ in lats_eixo for ln in lons_eixo]

    data = _get_json(
        f"https://api.open-meteo.com/v1/elevation?latitude={','.join(lats_flat)}&longitude={','.join(lons_flat)}",
        timeout_s,
    )
    elevs = data.get("elevation", [])
    if len(elevs) != tamanho * tamanho:
        raise RuntimeError("Resposta incompleta da API de elevação.")
    return np.array(elevs, dtype=float).reshape((tamanho, tamanho)), lats_eixo, lons_eixo


def estimar_impermeabilizacao_e_drenagem(
    local_info: Dict[str, Any], elevacao_m: np.ndarray, saturacao_solo: float
) -> Tuple[np.ndarray, float, float]:
    """Deriva automaticamente impermeabilização, drenagem urbana e limiar θ."""
    tipo = (local_info.get("tipo_osm") or "").lower()
    classe = (local_info.get("classe_osm") or "").lower()
    if classe == "highway" or tipo in {"primary", "secondary", "trunk", "commercial", "retail", "city"}:
        imp_base = 0.84
    elif tipo in {"village", "hamlet", "park", "forest", "farmland"}:
        imp_base = 0.35
    else:
        imp_base = 0.74

    z_norm = (elevacao_m - elevacao_m.min()) / max(1e-3, elevacao_m.max() - elevacao_m.min())
    imp_grid = np.clip(imp_base + 0.12 * (0.5 - z_norm), 0.20, 0.95)
    drenagem_auto = float(np.clip(2.4 - 1.1 * saturacao_solo - 0.5 * (imp_base - 0.5), 0.9, 3.2))
    limiar_auto = 0.60 if saturacao_solo >= 0.75 else 0.70
    return imp_grid, round(drenagem_auto, 2), limiar_auto


def gerar_diagnostico_topografico(
    elevacao_m: np.ndarray, df_dx: np.ndarray, df_dy: np.ndarray
) -> Dict[str, Any]:
    """Traduz o gradiente -∇f e a grade de relevo em um diagnóstico claro para qualquer pessoa."""
    meio = elevacao_m.shape[0] // 2
    z_user = float(elevacao_m[meio, meio])
    z_min = float(elevacao_m.min())
    z_max = float(elevacao_m.max())
    idx_min = np.unravel_index(int(np.argmin(elevacao_m)), elevacao_m.shape)

    # Direção para onde a água escoa no ponto do usuário (-df/dx, -df/dy)
    vx, vy = float(-df_dx[meio, meio]), float(-df_dy[meio, meio])
    declividade_pct = round(math.hypot(vx, vy) * 100.0, 2)
    ang = math.degrees(math.atan2(vy, vx))
    setores = ["Leste", "Nordeste", "Norte", "Noroeste", "Oeste", "Sudoeste", "Sul", "Sudeste"]
    dir_escoamento = setores[int(((ang + 22.5) % 360) // 45)] if declividade_pct >= 0.2 else "Terreno praticamente plano"

    dif_vale = round(z_user - z_min, 1)
    if dif_vale <= 2.5:
        resumo = (
            f"Atenção topográfica: seu ponto ({z_user:.1f} m) está próximo ao trecho mais baixo da região "
            f"(apenas {dif_vale:.1f} m acima do vale mínimo de {z_min:.1f} m), tendendo a receber água das encostas vizinhas."
        )
    else:
        resumo = (
            f"Seu ponto está a {z_user:.1f} m de altitude ({dif_vale:.1f} m acima do ponto mais baixo da região, {z_min:.1f} m). "
            f"A água tende a escoar para {dir_escoamento} (declividade de {declividade_pct:.1f}%), concentrando-se na depressão marcada em vermelho."
        )

    return {
        "altitude_usuario_m": round(z_user, 1),
        "altitude_minima_m": round(z_min, 1),
        "altitude_maxima_m": round(z_max, 1),
        "declividade_percentual": declividade_pct,
        "direcao_escoamento": dir_escoamento,
        "celula_ponto_mais_baixo": [int(idx_min[0]), int(idx_min[1])],
        "resumo_situacao": resumo,
    }
