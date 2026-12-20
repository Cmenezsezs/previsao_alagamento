# Alerta de Alagamento em Tempo Real — Brasil (Projeto Integrador UFPB)

**Sistema híbrido de detecção antecipada de alagamentos urbanos em tempo real**, desenvolvido como projeto interdisciplinar integrando **Cálculo Diferencial e Integral**, **Álgebra Linear**, **Estatística** e **Programação em Python** na **Universidade Federal da Paraíba (UFPB)**.

Projetado para operar em **qualquer máquina, celular ou navegador**, exigindo do usuário final apenas a **ativação do GPS** ou a digitação de uma **rua, bairro ou cidade** (em qualquer região do Brasil). Todos os parâmetros físicos e estatísticos — saturação prévia do solo, capacidade estimada de drenagem urbana, relevo real do entorno e limiar de alerta ($\theta$) — são obtidos ou inferidos automaticamente a partir de dados abertos em tempo real.

## Coordenação e Liderança Técnica

* **Orientador do Projeto e Responsável Chefe Técnico:** [@Cmenezsezs](https://github.com/Cmenezsezs) — Universidade Federal da Paraíba (UFPB)
* **Cursos Integrados:** Matemática, Estatística e Ciência da Computação

## Arquitetura em 3 Camadas

```mermaid
flowchart LR
    A["Camada 1: Dados Abertos em Tempo Real<br/>INMET + Open-Meteo 24h + GOES-19 + GPS/Geocoding"] --> B["Camada 2: Física do Terreno<br/>Copernicus DEM 9x9 + Gradiente -∇f + Matriz Esparsa A"]
    B --> C["Camada 3: IA Híbrida e Calibração<br/>MLP em NumPy + Fusão de Severidade INMET + Brier Score"]
    C --> D["API REST (FastAPI/Stdlib)<br/>e Painel Web Responsivo (Leaflet + Canvas)"]
```

| Camada | Responsabilidade | Fontes / Motores Utilizados |
| :--- | :--- | :--- |
| **Camada 1 — Meteorologia e Avisos Oficiais** | Ingestão de alertas vigentes por UF/município, histórico de 24h, previsão horária de 24h futuras e umidade real do solo | **INMET** (`apiprevmet3.inmet.gov.br` / espelho CORS), **Open-Meteo Weather API**, **NOAA GOES-19** (`s3://noaa-goes19/`) |
| **Camada 2 — Física e Topografia Real** | Construção de grade real $9 \times 9$ (\~1 km × 1 km), cálculo de declividade/escoamento e propagação hídrica conservativa | **Open-Meteo Elevation (Copernicus DEM)**, Diferenças Finitas ($-\nabla f$, $\nabla^2 f$) e Matriz Esparsa `scipy.sparse.csr_matrix` |
| **Camada 3 — IA Híbrida e Alerta** | Estimativa probabilística calibrada por célula, fusão com severidade oficial do INMET e geração de recomendações | **MLP 2 camadas em `NumPy` puro** (*backpropagation* analítico + $L_2$), *Brier Score* e limiar adaptativo $\theta$ |

## Fundamentação Matemática e Científica

O núcleo do sistema foi construído *do zero* em `NumPy` e `SciPy` (sem caixas-pretas no motor principal) para conectar diretamente a teoria de sala de aula ao problema real:

* **Cálculo Integral (Acúmulo e Memória do Solo):** integração numérica das séries horárias de chuva pelas **Regras dos Trapézios** e de **Simpson** para obter o volume acumulado ($V = \int r(t)\,dt$), somada a um núcleo exponencial de decaimento para quantificar a saturação prévia do solo.
* **Cálculo Multivariável (Escoamento Superficial):** sobre a superfície discreta de altitude real $z = f(x, y)$, calcula-se o gradiente negativo $-\nabla f(x, y)$ para determinar direção e magnitude do escoamento, e o Laplaciano discreto $\nabla^2 f$ para detectar bacias côncavas de represamento.
* **Álgebra Linear (Sistema Dinâmico Esparso):** a microbacia é modelada como um grafo direcionado representado por uma matriz esparsa estocástica por coluna $A \in \mathbb{R}^{N \times N}$ ($\sum_i A_{ij} = 1$, garantindo conservação de massa). A evolução da lâmina d'água segue:

  $$
  \mathbf{w}_{t+1} = \max\big(\mathbf{0},\; A\mathbf{w}_t + \mathbf{b}_t - \mathbf{d}_t\big)
  $$
* **Aprendizado de Máquina e Estatística (IA Calibrada):** rede neural `MLPAlagamento` (`Linear → ReLU → Linear → Sigmoid`) treinada por **Gradiente Descendente** com *backpropagation* analítico (Regra da Cadeia validada por *gradient check* numérico em `tests/test_pipeline.py`), regularização $L_2$ e avaliação de calibração via **Brier Score**.

## Fontes de Dados Abertas Integradas (Zero API Key)

| Domínio | Fonte / Provedor | Uso no Sistema |
| :--- | :--- | :--- |
| **Avisos Oficiais** | INMET (`apiprevmet3.inmet.gov.br/avisos/ativos`) + espelho CORS (`radarmeteorologico.com.br`) | Alertas vigentes de tempestade e chuvas intensas por UF/município |
| **Previsão e Solo** | Open-Meteo Weather API (`api.open-meteo.com/v1/forecast`) | Precipitação horária (24h passadas + 24h futuras) e umidade do solo (0–9 cm) |
| **Relevo Real** | Open-Meteo Elevation API (`api.open-meteo.com/v1/elevation` — Copernicus DEM) | Grade real $9 \times 9$ de altitudes (m) ao redor do GPS ou endereço |
| **Satélite (Opcional)** | NOAA GOES-19 AWS Open Data (`s3://noaa-goes19/`) | Canal 13 infravermelho (2 km) para *nowcasting* de nuvens convectivas |
| **Geocodificação** | Open-Meteo Geocoding + OpenStreetMap Nominatim + BigDataCloud | Busca em formato brasileiro (`São Paulo-SP`, `Arapiraca/AL`, ruas) e reverso de GPS |
| **Cartografia Web** | Leaflet + CARTO Voyager + Esri World Imagery | Mapa de ruas interativo e visão de satélite com sobreposição de risco |

## Estrutura do Repositório

```text
alerta_alagamento_brasil_inmet_v4/
├── api/
│   ├── app_fastapi.py              # API REST profissional (FastAPI + Swagger /docs + CORS)
│   └── server_stdlib.py            # Servidor HTTP zero-dependência extra (biblioteca padrão Python)
├── docs/
│   ├── especificacao_projeto_ufpb.md  # Enunciado oficial, cronograma de 15 semanas e rubrica
│   └── fundamentacao_matematica.md    # Deduções completas em LaTeX
├── scripts/
│   └── executar_pipeline_demo.py   # Execução offline completa (gera painel PNG e JSON em outputs/)
├── src/alerta_alagamento/
│   ├── ai_model.py                 # MLP em NumPy puro, backpropagation e métricas estatísticas
│   ├── calculus_rain.py            # Integração numérica (Trapézios, Simpson) e saturação do solo
│   ├── inmet_alerts.py             # Conector e filtro de avisos oficiais ativos do INMET
│   ├── realtime_feeds.py           # Geocodificação BR, Open-Meteo 24h, Copernicus DEM e diagnóstico
│   ├── satellite_ingestor.py       # Conector AWS S3 NOAA GOES-19 e nowcasting linear
│   ├── service.py                  # Orquestrador em 3 camadas (singleton da API)
│   └── topography_flow.py          # Gradiente -∇f, Laplaciano, matriz esparsa A e simulador
├── tests/
│   └── test_pipeline.py            # Testes unitários, gradient check da MLP e testes HTTP da API
├── web/
│   └── index.html                  # App web responsivo (modo API Python + modo navegador autônomo)
├── .github/workflows/ci.yml        # Integração Contínua (GitHub Actions)
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── CONTRIBUTING.md
└── requirements.txt
```

## Guia Rápido de Execução

### 1. Direto no Navegador ou Celular (Sem Instalar Nada)

Abra `web/index.html` diretamente no navegador ou publique a pasta `web/` no **GitHub Pages** (HTTPS é exigido por navegadores móveis para liberar o botão **Usar meu GPS**). Quando não detecta o backend Python, a página ativa automaticamente o modo autônomo em JavaScript consumindo as APIs abertas em tempo real.

### 2. Servidor Local em Python (Sem Instalar FastAPI)

```bash
PYTHONPATH=src python3 api/server_stdlib.py --host 0.0.0.0 --port 8000
```

Acesse `http://localhost:8000` no computador ou `http://<IP-LOCAL>:8000` em celulares conectados ao mesmo Wi-Fi.

### 3. API REST Profissional (FastAPI + Documentação Swagger)

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src uvicorn api.app_fastapi:app --host 0.0.0.0 --port 8000
```

* **Interface Web:** `http://localhost:8000/`
* **Swagger UI (Testar Endpoints):** `http://localhost:8000/docs`

### 4. Docker ou Deploy em Nuvem (HTTPS Automático)

```bash
docker compose up --build
```

Para publicar gratuitamente na web com HTTPS (liberando GPS em qualquer celular), conecte o repositório no **Render** utilizando o manifesto `render.yaml` incluso.

## Contrato da API REST

### `POST /api/analisar-local`

Recebe apenas coordenadas GPS (`lat`, `lon`) **ou** um endereço textual (`endereco`) e devolve o diagnóstico completo das 3 camadas:

```bash
curl -X POST http://localhost:8000/api/analisar-local \
  -H "Content-Type: application/json" \
  -d '{"endereco": "São Paulo-SP"}'
```

**Campos principais retornados no JSON:**

* `camada_1_inmet`: avisos oficiais vigentes do INMET (evento, severidade, cor e vigência);
* `camada_1_meteorologia`: acumulado 24h passadas/futuras, pico previsto (`mm/h`), horário do pico e série horária;
* `camada_2_topografia`: altitudes reais, declividade (%), direção cardeal do escoamento e diagnóstico textual;
* `camada_3_ia_e_alerta`: status final (`NORMAL`, `ATENCAO_AMARELO`, `ALERTA_VERMELHO`), probabilidade no ponto e no entorno, parâmetros calculados automaticamente e métricas da IA;
* `grade`: matrizes $9 \times 9$ de elevação, gradiente e probabilidade georreferenciada.

## Testes Automatizados e Qualidade

A suíte em `tests/test_pipeline.py` valida integrais numéricas exatas, gradiente topográfico, conservação de massa da matriz esparsa $A$, *gradient check* numérico vs. analítico da *backpropagation* da MLP, parser de UFs brasileiras, filtro de alertas do INMET e respostas HTTP da API:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Para executar a demonstração científica offline (gera relatório JSON e painel gráfico 2×2 em `outputs/`):

```bash
PYTHONPATH=src python3 scripts/executar_pipeline_demo.py
```

## Contribuição e Organização Pedagógica (UFPB)

Consulte [CONTRIBUTING.md](https://www.google.com/search?q=CONTRIBUTING.md) e [docs/especificacao_projeto_ufpb.md](https://www.google.com/search?q=docs%2Fespecificacao_projeto_ufpb.md) para o fluxo de *Issues*, *branches* por curso (`mat/`, `est/`, `comp/`) e política de revisão cruzada de *Pull Requests* entre **Matemática**, **Estatística** e **Ciência da Computação**.

## Aviso Operacional e Licença

Este projeto tem caráter **educacional e de pesquisa aplicada**. Em situações reais de emergência climática, consulte sempre os canais oficiais do **INMET** (`avisos.inmet.gov.br`) e da **Defesa Civil (199)**. Distribuído sob licença **MIT**.
