"""Servidor Web + API REST zero-dependência extra (funciona em qualquer máquina com Python)."""

from __future__ import annotations
import argparse
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alerta_alagamento.service import obter_servico


class AlertaHTTPHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_path: Path) -> None:
        body = html_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send_html(ROOT / "web" / "index.html")
            return

        if parsed.path == "/api/saude":
            srv = obter_servico()
            self._send_json({"status": "online", "versao": "2.0.0", "metricas_ia": srv.metricas_validacao})
            return

        if parsed.path == "/api/analisar-local":
            lat = float(params["lat"][0]) if "lat" in params else None
            lon = float(params["lon"][0]) if "lon" in params else None
            endereco = params["endereco"][0] if "endereco" in params else None
            chuva = float(params["chuva_override_mm_h"][0]) if "chuva_override_mm_h" in params else None
            try:
                self._send_json(obter_servico().avaliar_localizacao(lat, lon, endereco, chuva))
            except LookupError as exc:
                self._send_json({"erro": str(exc)}, status=404)
            except Exception as exc:
                self._send_json({"erro": str(exc)}, status=500)
            return

        self._send_json({"erro": "Rota não encontrada"}, status=404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/analisar-local":
            self._send_json({"erro": "Rota não encontrada"}, status=404)
            return

        tamanho = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(tamanho) if tamanho > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"erro": "JSON inválido"}, status=400)
            return

        try:
            resp = obter_servico().avaliar_localizacao(
                lat=req.get("lat"),
                lon=req.get("lon"),
                endereco=req.get("endereco"),
                chuva_override_mm_h=req.get("chuva_override_mm_h"),
            )
            self._send_json(resp)
        except LookupError as exc:
            self._send_json({"erro": str(exc)}, status=404)
        except Exception as exc:
            self._send_json({"erro": str(exc)}, status=500)

    def log_message(self, format: str, *args) -> None:
        pass


def criar_servidor(host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    obter_servico()
    return ThreadingHTTPServer((host, port), AlertaHTTPHandler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Servidor Alerta de Alagamento em Tempo Real - UFPB")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    srv = criar_servidor(args.host, args.port)
    print(f"Servidor rodando em http://{args.host}:{args.port} (Ctrl+C para encerrar)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Servidor encerrado.")
        srv.server_close()
