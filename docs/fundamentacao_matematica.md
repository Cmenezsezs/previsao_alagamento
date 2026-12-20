# Fundamentação Matemática do Modelo Híbrido

Este documento conecta os conteúdos formais de **Cálculo Diferencial e Integral**, **Álgebra Linear** e **Estatística** implementados em `src/alerta_alagamento/`.

## 1. Acúmulo de Chuva e Saturação (Cálculo Integral)

Dada a taxa de precipitação $r(t)$ (em $\text{mm/h}$) observada ou prevista no intervalo $[t_0, t_1]$, o volume acumulado é:

$$V = \int_{t_0}^{t_1} r(t)\,dt$$

Com amostras discretas $r_0, r_1, \dots, r_n$ igualmente espaçadas por passo $\Delta t$ (em horas):
- **Regra dos Trapézios:**
  $$V_{\text{trap}} = \frac{\Delta t}{2}\left(r_0 + 2\sum_{k=1}^{n-1} r_k + r_n\right), \quad \text{erro } \mathcal{O}(\Delta t^2)$$
- **Regra de Simpson (para $n$ par):**
  $$V_{\text{simp}} = \frac{\Delta t}{3}\left(r_0 + 4\sum_{k \text{ ímpar}} r_k + 2\sum_{k \text{ par}} r_k + r_n\right), \quad \text{erro } \mathcal{O}(\Delta t^4)$$

Para modelar a **memória de umidade do solo**, aplicamos um núcleo exponencial de decaimento:

$$S(t) = \int_{-\infty}^{t} r(\tau)\,e^{-\lambda (t - \tau)}\,d\tau$$

onde $\lambda > 0$ representa a taxa de drenagem/evaporação natural do solo urbano.

## 2. Escoamento Superficial (Cálculo Multivariável)

Representando a altitude do bairro por uma superfície discreta $z = f(x, y)$ (em metros) em uma grade de espaçamento $\Delta x, \Delta y$, o gradiente é aproximado por diferenças finitas centrais no interior da malha:

$$\nabla f(x_i, y_j) \approx \left(\frac{f_{i, j+1} - f_{i, j-1}}{2\Delta x},\; \frac{f_{i+1, j} - f_{i-1, j}}{2\Delta y}\right)$$

A água escoa na direção de maior declive, isto é, na direção de $-\nabla f(x, y)$. O **Laplaciano discreto** $\nabla^2 f = f_{xx} + f_{yy}$ ajuda a identificar regiões côncavas ($\nabla^2 f > 0$ e $\|\nabla f\|$ pequeno), que atuam como **bacias de acumulação**.

## 3. Propagação na Malha Urbana (Álgebra Linear)

Vetorizando a grade $M \times N$ em um vetor $\mathbf{w}_t \in \mathbb{R}^{MN}$ (lâmina d'água em cada célula no instante $t$), construímos uma **matriz esparsa de transferência** $A \in \mathbb{R}^{MN \times MN}$:
- Cada coluna $j$ distribui uma fração $\alpha \in (0, 1]$ da água da célula $j$ para os vizinhos $k$ de menor altitude proporcionalmente à diferença de cota $\max(0, z_j - z_k)$.
- A conservação de massa exige $\sum_{i} A_{ij} = 1$ para toda célula (nenhuma água é criada artificialmente).

A dinâmica discreta com entrada de chuva $\mathbf{b}_t$ e drenagem urbana (bueiros/infiltração) $\mathbf{d}_t$ é:

$$\mathbf{w}_{t+1} = \max\big(\mathbf{0},\; A\mathbf{w}_t + \mathbf{b}_t - \mathbf{d}_t\big)$$

## 4. Rede Neural MLP do Zero (Álgebra Linear + Regra da Cadeia)

Para cada célula $i$, o vetor de características $\mathbf{x}_i \in \mathbb{R}^d$ (chuva prevista, saturação $S$, lâmina simulada $w_i$, declividade $\|\nabla f\|$, impermeabilização) passa por uma MLP de 2 camadas:

$$\mathbf{z}^{(1)} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)}, \quad \mathbf{a}^{(1)} = \text{ReLU}(\mathbf{z}^{(1)})$$
$$\mathbf{z}^{(2)} = \mathbf{a}^{(1)}\mathbf{W}^{(2)} + b^{(2)}, \quad \hat{\mathbf{y}} = \sigma(\mathbf{z}^{(2)}) = \frac{1}{1 + e^{-\mathbf{z}^{(2)}}}$$

Minimizamos a **Entropia Cruzada Binária** com regularização $L_2$:

$$\mathcal{L}(\Theta) = -\frac{1}{N}\sum_{i=1}^N \Big[y_i \ln(\hat{y}_i) + (1 - y_i)\ln(1 - \hat{y}_i)\Big] + \frac{\lambda}{2N}\left(\|\mathbf{W}^{(1)}\|_F^2 + \|\mathbf{W}^{(2)}\|_F^2\right)$$

Pela **Regra da Cadeia**, os gradientes analíticos são:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(2)}} = \frac{1}{N}(\hat{\mathbf{y}} - \mathbf{y}), \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}^{(2)}} = (\mathbf{a}^{(1)})^T \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(2)}} + \frac{\lambda}{N}\mathbf{W}^{(2)}$$
$$\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(1)}} = \left(\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(2)}}(\mathbf{W}^{(2)})^T\right) \odot \mathbb{I}(\mathbf{z}^{(1)} > 0)$$

## 5. Calibração Estatística

Para que $\hat{y}_i$ seja interpretado como uma probabilidade real de alagamento (e não apenas uma pontuação arbitrária), avaliamos o **Brier Score**:

$$\text{BS} = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)^2$$

Quanto menor o Brier Score (mais próximo de $0$), melhor calibradas estão as probabilidades usadas para disparar alertas junto ao INMET.
