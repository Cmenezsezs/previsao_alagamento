"""Testes automatizados das 3 camadas (INMET + 24h + Relevo/Fluxo + IA + API HTTP)."""

from __future__ import annotations
import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from alerta_alagamento import (
    MLPAlagamento,
    calcular_gradiente_topografico,
    construir_matriz_fluxo,
    gerar_relevo_sintetico_bairro,
    integrar_simpson,
    integrar_trapezios,
)
from alerta_alagamento.inmet_alerts import filtrar_avisos_inmet_por_local, resolver_uf
from alerta_alagamento.realtime_feeds import (
    estimar_impermeabilizacao_e_drenagem,
    extrair_termo_e_uf,
    gerar_diagnostico_topografico,
)
from api.server_stdlib import criar_servidor


class TestCamadasEMatematica(unittest.TestCase):
    def test_integracao_numerica_exata_para_polinomio_cubico(self):
        t = np.linspace(0.0, 2.0, 21)
        y = t**3
        dt = t[1] - t[0]
        self.assertAlmostEqual(integrar_simpson(y, dt), 4.0, places=6)
        self.assertAlmostEqual(integrar_trapezios(y, dt), 4.0, places=1)

    def test_gradiente_topografico_e_diagnostico(self):
        elev, _ = gerar_relevo_sintetico_bairro(9, 9, espacamento_m=120.0)
        df_dx, df_dy, _ = calcular_gradiente_topografico(elev, espacamento_m=120.0)
        diag = gerar_diagnostico_topografico(elev, df_dx, df_dy)
        self.assertIn("resumo_situacao", diag)
        self.assertLessEqual(diag["altitude_minima_m"], diag["altitude_usuario_m"])

    def test_conservacao_de_massa_matriz_fluxo(self):
        elev, _ = gerar_relevo_sintetico_bairro(12, 12)
        A = construir_matriz_fluxo(elev, fracao_escoamento=0.7)
        np.testing.assert_allclose(np.asarray(A.sum(axis=0)).ravel(), np.ones(elev.size), atol=1e-12)

    def test_gradient_check_backpropagation_mlp(self):
        rng = np.random.default_rng(10)
        X = rng.normal(size=(12, 4))
        y = rng.integers(0, 2, size=12).astype(float)
        mlp = MLPAlagamento(n_features=4, n_hidden=5, reg_l2=0.05, seed=10)
        _, cache = mlp.forward(X)
        grads = mlp.backward(y, cache)

        eps = 1e-6
        for param_name, grad_name in [("W1", "dW1"), ("b1", "db1"), ("W2", "dW2"), ("b2", "db2")]:
            param = getattr(mlp, param_name)
            grad_num = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = param[idx]
                param[idx] = orig + eps
                lp = mlp.calcular_perda(y, mlp.forward(X)[0])
                param[idx] = orig - eps
                lm = mlp.calcular_perda(y, mlp.forward(X)[0])
                param[idx] = orig
                grad_num[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            np.testing.assert_allclose(grads[grad_name], grad_num, atol=1e-5, rtol=1e-4)

    def test_parser_uf_e_filtro_inmet(self):
        self.assertEqual(extrair_termo_e_uf("São Paulo-SP"), ("São Paulo", "São Paulo"))
        self.assertEqual(extrair_termo_e_uf("Arapiraca/AL"), ("Arapiraca", "Alagoas"))
        self.assertEqual(resolver_uf("Paraíba"), "PB")

        amostra_inmet = [
            {"descricao": "Tempestade", "severidade": "Perigo", "estados": "SP, PR", "municipios": "São Paulo (SP), Campinas (SP)"},
            {"descricao": "Baixa Umidade", "severidade": "Perigo Potencial", "estados": "PB", "municipios": "João Pessoa (PB)"},
        ]
        res_sp = filtrar_avisos_inmet_por_local(amostra_inmet, cidade="São Paulo", uf="SP")
        self.assertEqual(len(res_sp), 1)
        self.assertEqual(res_sp[0]["cor_inmet"], "LARANJA")
        self.assertTrue(res_sp[0]["relacionado_a_chuva"])
        self.assertGreater(res_sp[0]["peso_risco_chuva"], 0.2)


class TestApiEmCamadas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = criar_servidor("127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_frontend_e_endpoint_3_camadas(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertIn("Avisos Oficiais do INMET", html)
            self.assertIn("Relevo Real e Escoamento", html)

        payload = json.dumps({"lat": -23.5505, "lon": -46.6333, "chuva_override_mm_h": 60.0}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/analisar-local",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertIn("camada_1_inmet", res)
            self.assertIn("camada_1_meteorologia", res)
            self.assertIn("camada_2_topografia", res)
            self.assertIn("camada_3_ia_e_alerta", res)
            self.assertIn("resumo_situacao", res["camada_2_topografia"])


if __name__ == "__main__":
    unittest.main()
