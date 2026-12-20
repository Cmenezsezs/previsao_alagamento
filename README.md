# Alerta de Alagamento em Tempo Real — UFPB (Projeto de Integração das turmas de Cálculo, álgebra Linear e programação Python)

## Coordenação e Liderança Técnica

- **Orientador do Projeto e Responsável Chefe Técnico:** [@Cmenezsezs](https://github.com/Cmenezsezs) — Universidade Federal da Paraíba (UFPB)

Sistema pronto para qualquer pessoa usar em **tempo real** no **celular, notebook ou navegador**, exigindo apenas que o usuário **ative o GPS** ou **digite sua rua, bairro ou cidade**.

Todos os parâmetros técnicos — **saturação prévia do solo**, **capacidade de drenagem**, **relevo real do entorno** e **limiar de alerta ($\theta$)** — são obtidos ou calculados automaticamente a partir de fontes abertas em tempo real.

## Dados Reais Integrados Automaticamente (Gratuitos e sem API Key)

1. **Localização por GPS ou Endereço:** Geolocation API do navegador + geocodificação direta/reversa do **OpenStreetMap (Nominatim)**.
2. **Chuva Real (últimas 24h + próximas 6h, incluindo resolução de 15 min) e Umidade Real do Solo:** **Open-Meteo Weather API**.
3. **Relevo Real 9×9 (~1 km × 1 km centrado no usuário):** **Open-Meteo Elevation API (Copernicus DEM / SRTM)**.
4. **Satélite NOAA GOES-19 (Canal 13 IR):** conector pronto em `src/alerta_alagamento/satellite_ingestor.py` (`s3://noaa-goes19/`).
5. **Mapa de Ruas Interativo:** **Leaflet + OpenStreetMap** com camada de risco de alagamento sobreposta.

## Como Usar Imediatamente

- **No navegador ou celular (sem instalar nada):** abra `web/index.html` ou publique `web/` no **GitHub Pages** (HTTPS obrigatório para o botão **Usar meu GPS** em celulares).
- **Na rede local (PC + celulares no Wi-Fi):**
  ```bash
  PYTHONPATH=src python3 api/server_stdlib.py --host 0.0.0.0 --port 8000
  ```
- **API REST Profissional (FastAPI + Swagger `/docs`):**
  ```bash
  pip install -r requirements.txt
  PYTHONPATH=src uvicorn api.app_fastapi:app --host 0.0.0.0 --port 8000
  ```
- **Docker / Nuvem (HTTPS automático para GPS no celular):** use `docker compose up --build` ou conecte o repositório no **Render** com `render.yaml`.

## Testes Automatizados

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
