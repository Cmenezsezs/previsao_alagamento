"""Camada 1 — Conector de Avisos Oficiais Ativos do INMET para todo o Brasil.

Fontes consultadas em ordem de prioridade:
1. API Oficial do INMET: https://apiprevmet3.inmet.gov.br/avisos/ativos
   (envia User-Agent de navegador para evitar bloqueio de conexão).
2. Espelho aberto com CORS liberado: https://radarmeteorologico.com.br/api/v1/alertas?uf=<UF>
"""

from __future__ import annotations
import json
import unicodedata
import urllib.parse
import urllib.request
from typing import Any, Dict, List

BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

NOME_PARA_UF = {
    "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM", "bahia": "BA",
    "ceara": "CE", "distrito federal": "DF", "espirito santo": "ES", "goias": "GO",
    "maranhao": "MA", "mato grosso": "MT", "mato grosso do sul": "MS", "minas gerais": "MG",
    "para": "PA", "paraiba": "PB", "parana": "PR", "pernambuco": "PE", "piaui": "PI",
    "rio de janeiro": "RJ", "rio grande do norte": "RN", "rio grande do sul": "RS",
    "rondonia": "RO", "roraima": "RR", "santa catarina": "SC", "sao paulo": "SP",
    "sergipe": "SE", "tocantins": "TO",
}


def normalizar_texto(s: str) -> str:
    nfkd = unicodedata.normalize("NFD", s or "")
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower().strip()


def resolver_uf(estado_ou_uf: str) -> str:
    txt = normalizar_texto(estado_ou_uf)
    if len(txt) == 2 and txt.upper() in NOME_PARA_UF.values():
        return txt.upper()
    return NOME_PARA_UF.get(txt, "")


def _classificar_severidade(sev: str) -> Dict[str, Any]:
    s = normalizar_texto(sev)
    if "grande perigo" in s or "vermelho" in s or "extreme" in s:
        return {"nivel": "GRANDE_PERIGO", "cor": "VERMELHO", "peso_risco": 0.45}
    if "perigo" in s and "potencial" not in s or "laranja" in s or "severe" in s:
        return {"nivel": "PERIGO", "cor": "LARANJA", "peso_risco": 0.30}
    if "potencial" in s or "amarelo" in s or "moderate" in s:
        return {"nivel": "PERIGO_POTENCIAL", "cor": "AMARELO", "peso_risco": 0.15}
    return {"nivel": "INFORMATIVO", "cor": "CINZA", "peso_risco": 0.0}


def _eh_evento_hidrologico(evento: str) -> bool:
    e = normalizar_texto(evento)
    palavras = ("chuva", "tempestade", "alagamento", "inundacao", "acumulado", "temporal", "ciclone")
    return any(p in e for p in palavras)


def filtrar_avisos_inmet_por_local(
    lista_bruta: List[Dict[str, Any]],
    cidade: str = "",
    uf: str = "",
) -> List[Dict[str, Any]]:
    """Filtra avisos oficiais do INMET aplicáveis à cidade e/ou UF pesquisada."""
    cid_norm = normalizar_texto(cidade)
    uf_norm = uf.upper().strip()
    encontrados: List[Dict[str, Any]] = []

    for item in lista_bruta:
        evento = str(item.get("descricao") or item.get("evento") or item.get("event") or "Aviso Meteorológico")
        sev_txt = str(item.get("severidade") or item.get("severity") or "")
        estados_raw = str(item.get("estados") or item.get("uf") or item.get("areaDesc") or "")
        municipios_raw = str(item.get("municipios") or item.get("municipios_afetados") or "")

        bate_uf = bool(uf_norm) and (uf_norm in estados_raw.upper())
        bate_cidade = bool(cid_norm) and (cid_norm in normalizar_texto(municipios_raw))

        if not (bate_cidade or bate_uf):
            continue

        sev_info = _classificar_severidade(sev_txt)
        hidro = _eh_evento_hidrologico(evento)
        encontrados.append(
            {
                "evento": evento,
                "severidade": sev_txt or sev_info["nivel"],
                "cor_inmet": sev_info["cor"],
                "peso_risco_chuva": sev_info["peso_risco"] if hidro else 0.0,
                "relacionado_a_chuva": hidro,
                "inicio": str(item.get("inicio") or item.get("data_inicio") or item.get("onset") or ""),
                "fim": str(item.get("fim") or item.get("data_fim") or item.get("expires") or ""),
                "correspondencia": "municipio" if bate_cidade else "estado",
                "riscos": item.get("riscos") or item.get("instruction") or [],
            }
        )

    # Prioriza alertas de chuva/tempestade mais severos primeiro
    encontrados.sort(key=lambda a: (a["relacionado_a_chuva"], a["peso_risco_chuva"]), reverse=True)
    return encontrados


def buscar_avisos_oficiais_inmet(
    cidade: str = "",
    estado_ou_uf: str = "",
    timeout_s: float = 8.0,
) -> Dict[str, Any]:
    """Busca avisos oficiais vigentes do INMET para o município/UF informado."""
    uf = resolver_uf(estado_ou_uf)

    # 1. Tenta API Oficial do INMET diretamente
    try:
        req = urllib.request.Request(
            "https://apiprevmet3.inmet.gov.br/avisos/ativos",
            headers={"User-Agent": BROWSER_UA, "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        lista: List[Dict[str, Any]] = []
        if isinstance(raw, dict):
            for chave in ("hoje", "futuro", "ativos"):
                if isinstance(raw.get(chave), list):
                    lista.extend(raw[chave])
        elif isinstance(raw, list):
            lista = raw

        avisos = filtrar_avisos_inmet_por_local(lista, cidade=cidade, uf=uf)
        return {
            "fonte": "INMET Oficial (apiprevmet3.inmet.gov.br)",
            "conectado": True,
            "uf": uf,
            "avisos": avisos,
            "peso_risco_chuva_max": max((a["peso_risco_chuva"] for a in avisos), default=0.0),
        }
    except Exception:
        pass

    # 2. Fallback: espelho público de alertas do INMET (RadarMeteorológico)
    if uf:
        try:
            url = f"https://radarmeteorologico.com.br/api/v1/alertas?uf={urllib.parse.quote(uf)}"
            req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            lista = raw.get("alertas", []) if isinstance(raw, dict) else []
            avisos = filtrar_avisos_inmet_por_local(lista, cidade=cidade, uf=uf)
            return {
                "fonte": "INMET via RadarMeteorológico",
                "conectado": True,
                "uf": uf,
                "avisos": avisos,
                "peso_risco_chuva_max": max((a["peso_risco_chuva"] for a in avisos), default=0.0),
            }
        except Exception:
            pass

    return {
        "fonte": "INMET indisponível no momento (modo offline)",
        "conectado": False,
        "uf": uf,
        "avisos": [],
        "peso_risco_chuva_max": 0.0,
    }
