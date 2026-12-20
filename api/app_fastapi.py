"""API REST em FastAPI — recebe apenas GPS (lat, lon) ou endereço e calcula tudo em tempo real."""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alerta_alagamento.service import obter_servico

app = FastAPI(
    title="Alerta de Alagamento em Tempo Real — UFPB",
    description="Recebe GPS ou endereço (rua, bairro ou cidade) e estima a probabilidade de alagamento automaticamente.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnaliseLocalRequest(BaseModel):
    lat: Optional[float] = None
    lon: Optional[float] = None
    endereco: Optional[str] = None
    chuva_override_mm_h: Optional[float] = None


@app.get("/")
def pagina_inicial():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/saude")
def saude():
    srv = obter_servico()
    return {"status": "online", "versao": "2.0.0", "metricas_ia": srv.metricas_validacao}


@app.post("/api/analisar-local")
def analisar_local_post(req: AnaliseLocalRequest):
    srv = obter_servico()
    try:
        return srv.avaliar_localizacao(
            lat=req.lat,
            lon=req.lon,
            endereco=req.endereco,
            chuva_override_mm_h=req.chuva_override_mm_h,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/analisar-local")
def analisar_local_get(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    endereco: Optional[str] = None,
    chuva_override_mm_h: Optional[float] = None,
):
    return analisar_local_post(
        AnaliseLocalRequest(
            lat=lat, lon=lon, endereco=endereco, chuva_override_mm_h=chuva_override_mm_h
        )
    )
