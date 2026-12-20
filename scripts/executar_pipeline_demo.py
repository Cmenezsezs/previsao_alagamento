"""Demonstração ponta a ponta do Projeto Integrador UFPB (Física + Satélite + IA)."""

from __future__ import annotations
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Garante importação do pacote em src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alerta_alagamento import (
    MLPAlagamento,
    avaliar_metricas_estatisticas,
    calcular_gradiente_topografico,
    construir_matriz_fluxo,
    estimar_chuva_ir,
    gerar_alertas_por_trecho,
    gerar_relevo_sintetico_bairro,
    gerar_sequencia_satelite_sintetica,
    identificar_bacias_acumulo,
    indice_saturacao_solo,
    integrar_simpson,
    integrar_trapezios,
    nowcast_linear_satelite,
    simular_escoamento,
)


def montar_dataset_treinamento(
    elevacao_m: np.ndarray,
    impermeabilizacao: np.ndarray,
    matriz_fluxo,
    norma_grad: np.ndarray,
    laplaciano: np.ndarray,
    n_cenarios: int = 24,
    seed: int = 123,
):
    """Cria cenários variados de chuva e saturação para treinar e validar a MLP."""
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    for i in range(n_cenarios):
        intensidade = rng.uniform(0.55, 1.45)
        saturacao = rng.uniform(0.15, 0.95)
        seq_ir = gerar_sequencia_satelite_sintetica(
            quadros=6,
            altura=elevacao_m.shape[0],
            largura=elevacao_m.shape[1],
            intensidade_tempestade=intensidade,
            seed=seed + i,
        )
        seq_chuva = estimar_chuva_ir(seq_ir)
        chuva_prevista = nowcast_linear_satelite(seq_chuva, passos_futuros=3)
        lamina = simular_escoamento(
            matriz_fluxo=matriz_fluxo,
            chuva_mm_passo=chuva_prevista / 6.0,
            impermeabilizacao=impermeabilizacao,
            saturacao_solo=saturacao,
            passos=12,
        )

        # Features por célula: [chuva_prevista, saturacao, lamina_simulada, norma_grad, laplaciano, impermeabilizacao]
        feats = np.column_stack(
            [
                chuva_prevista.ravel(),
                np.full(elevacao_m.size, saturacao),
                lamina.ravel(),
                norma_grad.ravel(),
                laplaciano.ravel(),
                impermeabilizacao.ravel(),
            ]
        )

        # Rótulo de alagamento (> 45 mm acumulados + pequeno ruído observacional)
        logit_real = 0.22 * (lamina.ravel() - 18.0) + 1.8 * (impermeabilizacao.ravel() - 0.55)
        prob_real = 1.0 / (1.0 + np.exp(-np.clip(logit_real, -20, 20)))
        y_bin = (rng.random(elevacao_m.size) < prob_real).astype(int)

        X_list.append(feats)
        y_list.append(y_bin)

    return np.vstack(X_list), np.concatenate(y_list)


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cálculo Integral: chuva recente (últimas 6 horas a cada 30 min)
    chuva_recente_mm_h = np.array([4, 6, 12, 18, 25, 32, 28, 20, 15, 22, 35, 42, 48], dtype=float)
    vol_trap = integrar_trapezios(chuva_recente_mm_h, dt_horas=0.5)
    vol_simp = integrar_simpson(chuva_recente_mm_h, dt_horas=0.5)
    sat_atual = indice_saturacao_solo(chuva_recente_mm_h, dt_horas=0.5)

    # 2. Topografia e Álgebra Linear
    elevacao_m, impermeabilizacao = gerar_relevo_sintetico_bairro(24, 24, espacamento_m=50.0)
    df_dx, df_dy, norma_grad = calcular_gradiente_topografico(elevacao_m, espacamento_m=50.0)
    laplaciano = identificar_bacias_acumulo(elevacao_m, espacamento_m=50.0)
    matriz_A = construir_matriz_fluxo(elevacao_m, fracao_escoamento=0.65)

    # 3. Treinamento e validação da IA (MLP em NumPy)
    X_all, y_all = montar_dataset_treinamento(
        elevacao_m, impermeabilizacao, matriz_A, norma_grad, laplaciano
    )
    corte = int(0.8 * X_all.shape[0])
    X_train, X_val = X_all[:corte], X_all[corte:]
    y_train, y_val = y_all[:corte], y_all[corte:]

    mlp = MLPAlagamento(n_features=X_train.shape[1], n_hidden=16, lr=0.25, reg_l2=1e-3, seed=42)
    mlp.fit(X_train, y_train, epocas=600)

    probas_val = mlp.predict_proba(X_val)
    metricas = avaliar_metricas_estatisticas(y_val, probas_val, limiar=0.5)

    # 4. Cenário em tempo real (tempestade chegando via GOES-19)
    seq_ir_atual = gerar_sequencia_satelite_sintetica(quadros=6, altura=24, largura=24, intensidade_tempestade=1.25, seed=99)
    chuva_prevista_atual = nowcast_linear_satelite(estimar_chuva_ir(seq_ir_atual), passos_futuros=3)
    lamina_atual = simular_escoamento(
        matriz_fluxo=matriz_A,
        chuva_mm_passo=chuva_prevista_atual / 6.0,
        impermeabilizacao=impermeabilizacao,
        saturacao_solo=sat_atual,
        passos=12,
    )

    X_atual = np.column_stack(
        [
            chuva_prevista_atual.ravel(),
            np.full(elevacao_m.size, sat_atual),
            lamina_atual.ravel(),
            norma_grad.ravel(),
            laplaciano.ravel(),
            impermeabilizacao.ravel(),
        ]
    )
    proba_grid = mlp.predict_proba(X_atual).reshape(elevacao_m.shape)
    relatorio_alerta = gerar_alertas_por_trecho(proba_grid, nome_bairro="Microbacia Exemplo (João Pessoa - PB)")
    relatorio_alerta["chuva_acumulada_6h_trapezios_mm"] = round(vol_trap, 2)
    relatorio_alerta["chuva_acumulada_6h_simpson_mm"] = round(vol_simp, 2)
    relatorio_alerta["indice_saturacao_solo"] = round(sat_atual, 3)
    relatorio_alerta["metricas_validacao_ia"] = metricas

    json_path = out_dir / "alerta_exemplo.json"
    json_path.write_text(json.dumps(relatorio_alerta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Painel gráfico 2x2
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), dpi=140)
    fig.suptitle(
        "Alerta Antecipado de Alagamento — Simulação Física + Satélite + IA (UFPB)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Painel 1: Relevo + vetores -∇f
    im0 = axes[0, 0].imshow(elevacao_m, cmap="terrain", origin="lower")
    step = 2
    Y_idx, X_idx = np.mgrid[0:24:step, 0:24:step]
    axes[0, 0].quiver(
        X_idx, Y_idx, -df_dx[::step, ::step], -df_dy[::step, ::step],
        color="#1f2937", scale=1.4, width=0.004
    )
    axes[0, 0].set_title("1. Relevo (m) e Escoamento (-∇f)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    # Painel 2: Lâmina simulada (Matriz de Fluxo A)
    im1 = axes[0, 1].imshow(lamina_atual, cmap="Blues", origin="lower")
    axes[0, 1].set_title("2. Lâmina Simulada pela Matriz A (mm)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Painel 3: Curva de perda da MLP em NumPy
    axes[1, 0].plot(mlp.historico_perda_, color="#2563eb", linewidth=2.0)
    axes[1, 0].set_title(f"3. Convergência MLP (Brier = {metricas['brier_score']:.3f})")
    axes[1, 0].set_xlabel("Época (Gradiente Descendente)")
    axes[1, 0].set_ylabel("Entropia Cruzada + L2")
    axes[1, 0].grid(True, linestyle="--", alpha=0.35)

    # Painel 4: Mapa de Probabilidade de Alagamento
    im3 = axes[1, 1].imshow(proba_grid, cmap="YlOrRd", vmin=0.0, vmax=1.0, origin="lower")
    axes[1, 1].set_title(f"4. Probabilidade de Alagamento (Status: {relatorio_alerta['status_geral']})")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = out_dir / "painel_risco_alagamento.png"
    fig.savefig(png_path, dpi=140)
    plt.close(fig)

    print("Pipeline concluído com sucesso!")
    print(f"Chuva 6h (Trapézios): {vol_trap:.2f} mm | (Simpson): {vol_simp:.2f} mm | Saturação: {sat_atual:.2f}")
    print(f"Métricas IA (validação): {metricas}")
    print(f"Status do Alerta: {relatorio_alerta['status_geral']} (máx P = {relatorio_alerta['probabilidade_maxima']:.2%})")
    print(f"Arquivos gerados: {json_path} e {png_path}")


if __name__ == "__main__":
    main()
