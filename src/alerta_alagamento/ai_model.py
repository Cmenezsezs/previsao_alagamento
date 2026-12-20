"""Rede Neural MLP implementada do zero em NumPy + métricas de calibração estatística."""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class MLPAlagamento:
    """MLP de 2 camadas (Linear -> ReLU -> Linear -> Sigmoid) implementada do zero em NumPy.

    Projetada para que alunos de Matemática, Estatística e Computação inspecionem
    explicitamente a multiplicação matricial, a entropia cruzada binária e a
    Regra da Cadeia (backpropagation).
    """

    def __init__(
        self,
        n_features: int,
        n_hidden: int = 16,
        lr: float = 0.08,
        reg_l2: float = 1e-3,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        # Inicialização de He para camada ReLU
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / n_features), size=(n_features, n_hidden))
        self.b1 = np.zeros((1, n_hidden), dtype=float)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros((1, 1), dtype=float)

        self.lr = lr
        self.reg_l2 = reg_l2
        self.media_: np.ndarray | None = None
        self.desvio_: np.ndarray | None = None
        self.historico_perda_: List[float] = []

    def _padronizar(self, X: np.ndarray, ajustar: bool = False) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if ajustar:
            self.media_ = X.mean(axis=0, keepdims=True)
            self.desvio_ = np.where(X.std(axis=0, keepdims=True) < 1e-8, 1.0, X.std(axis=0, keepdims=True))
        if self.media_ is None or self.desvio_ is None:
            return X
        return (X - self.media_) / self.desvio_

    def forward(self, X_norm: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Executa a propagação direta e devolve probabilidades e cache para backpropagation."""
        z1 = X_norm @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)  # ReLU
        z2 = a1 @ self.W2 + self.b2
        y_hat = _sigmoid(z2)
        cache = {"X": X_norm, "z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat}
        return y_hat, cache

    def calcular_perda(self, y_true: np.ndarray, y_hat: np.ndarray) -> float:
        """Entropia cruzada binária (log-loss) com regularização L2."""
        y = y_true.reshape(-1, 1)
        eps = 1e-12
        p = np.clip(y_hat, eps, 1.0 - eps)
        bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        l2 = (self.reg_l2 / (2.0 * y.shape[0])) * (np.sum(self.W1**2) + np.sum(self.W2**2))
        return float(bce + l2)

    def backward(self, y_true: np.ndarray, cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Calcula os gradientes analíticos via Regra da Cadeia."""
        y = y_true.reshape(-1, 1)
        n = y.shape[0]
        X_norm, z1, a1, y_hat = cache["X"], cache["z1"], cache["a1"], cache["y_hat"]

        dz2 = (y_hat - y) / n
        dW2 = a1.T @ dz2 + (self.reg_l2 / n) * self.W2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X_norm.T @ dz1 + (self.reg_l2 / n) * self.W1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

    def fit(self, X: np.ndarray, y: np.ndarray, epocas: int = 350) -> "MLPAlagamento":
        """Treina a rede neural usando Gradiente Descendente."""
        X_norm = self._padronizar(X, ajustar=True)
        y_arr = np.asarray(y, dtype=float).reshape(-1, 1)
        self.historico_perda_ = []

        for _ in range(epocas):
            y_hat, cache = self.forward(X_norm)
            perda = self.calcular_perda(y_arr, y_hat)
            self.historico_perda_.append(perda)
            grads = self.backward(y_arr, cache)

            self.W1 -= self.lr * grads["dW1"]
            self.b1 -= self.lr * grads["db1"]
            self.W2 -= self.lr * grads["dW2"]
            self.b2 -= self.lr * grads["db2"]

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Retorna vetor 1D com a probabilidade estimada P(alagamento | X)."""
        X_norm = self._padronizar(X, ajustar=False)
        y_hat, _ = self.forward(X_norm)
        return y_hat.ravel()


def avaliar_metricas_estatisticas(
    y_true: np.ndarray, probas: np.ndarray, limiar: float = 0.5
) -> Dict[str, float]:
    """Calcula Brier Score, acurácia, precisão, revocação e F1-score."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probas, dtype=float).ravel()
    y_pred = (p >= limiar).astype(int)

    tp = int(np.sum((y == 1) & (y_pred == 1)))
    fp = int(np.sum((y == 0) & (y_pred == 1)))
    fn = int(np.sum((y == 1) & (y_pred == 0)))
    tn = int(np.sum((y == 0) & (y_pred == 0)))

    brier = float(np.mean((p - y) ** 2))
    acuracia = (tp + tn) / max(1, y.size)
    precisao = tp / max(1, tp + fp)
    revocacao = tp / max(1, tp + fn)
    f1 = 2.0 * precisao * revocacao / max(1e-12, precisao + revocacao)

    return {
        "brier_score": round(brier, 4),
        "acuracia": round(acuracia, 4),
        "precisao": round(precisao, 4),
        "revocacao": round(revocacao, 4),
        "f1_score": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def gerar_alertas_por_trecho(
    probabilidades_grid: np.ndarray,
    limiar_atencao: float = 0.40,
    limiar_alerta: float = 0.70,
    nome_bairro: str = "Bairro Exemplo (João Pessoa - PB)",
) -> Dict[str, object]:
    """Agrupa probabilidades por nível de alerta compatível com avisos meteorológicos."""
    grid = np.asarray(probabilidades_grid, dtype=float)
    linhas, colunas = grid.shape
    pontos_criticos = []

    for r in range(linhas):
        for c in range(colunas):
            prob = float(grid[r, c])
            if prob >= limiar_alerta:
                nivel = "ALERTA_ALAGAMENTO"
            elif prob >= limiar_atencao:
                nivel = "ATENCAO"
            else:
                continue
            pontos_criticos.append(
                {
                    "celula": [r, c],
                    "probabilidade": round(prob, 4),
                    "nivel": nivel,
                }
            )

    pontos_criticos.sort(key=lambda item: item["probabilidade"], reverse=True)
    n_alerta = sum(1 for p in pontos_criticos if p["nivel"] == "ALERTA_ALAGAMENTO")
    n_atencao = sum(1 for p in pontos_criticos if p["nivel"] == "ATENCAO")

    status_geral = (
        "ALERTA_VERMELHO"
        if n_alerta >= 10
        else ("ATENCAO_AMARELO" if (n_alerta > 0 or n_atencao >= 10) else "NORMAL")
    )

    return {
        "bairro": nome_bairro,
        "status_geral": status_geral,
        "probabilidade_maxima": round(float(grid.max()), 4),
        "celulas_em_alerta": n_alerta,
        "celulas_em_atencao": n_atencao,
        "top_10_pontos_criticos": pontos_criticos[:10],
    }
