# Especificação Oficial do Projeto Integrador — UFPB

**Disciplinas integradas:** Álgebra Linear e Cálculo Diferencial e Integral  
**Cursos participantes:** Matemática, Estatística e Ciência da Computação  
**Tema:** Detecção Antecipada de Alagamentos Urbanos com Satélite, Física e IA  

## 1. Problema Real

Os avisos meteorológicos regionais (como os do INMET) informam o risco de chuva intensa em uma cidade ou microrregião, mas não indicam **quais bairros ou trechos de rua têm maior probabilidade de alagar** nas próximas 1 a 2 horas. O desafio de cada equipe é desenvolver e documentar um pacote Python aberto no GitHub que combine dados de precipitação, topografia urbana, escoamento matricial e IA para estimar a probabilidade calibrada de alagamento.

## 2. Formação dos Squads

- Equipes de **3 a 5 estudantes**, preferencialmente com ao menos 1 representante de cada curso.
- Toda a gestão deve ocorrer no GitHub (Issues, branches, Pull Requests com revisão cruzada).

## 3. Cronograma Sugerido (15 Semanas)

| Semanas | Marco | Entregável Principal |
| :--- | :--- | :--- |
| **1 – 3** | Setup e recorte geográfico | Repositório configurado, escolha de 1–2 bairros de João Pessoa e abertura das Issues |
| **4 – 6** | Chuva e Topografia | Módulo de integração numérica (`calculus_rain.py`) + cálculo do gradiente $-
abla f(x,y)$ |
| **7 – 9** | Matriz de Fluxo e Satélite | Matriz esparsa $A$ (`topography_flow.py`) + leitura de recortes GOES-19 / GPM IMERG |
| **10 – 12** | IA Híbrida e Calibração | MLP em NumPy (`ai_model.py`), *gradient check*, *Brier Score* e calibração do limiar $	heta$ |
| **13 – 14** | Revisão cruzada e documentação | PRs revisados entre cursos, `README.md` reproduzível e painel visual final |
| **15** | Seminário de entrega | Apresentação ao vivo (10 min) rodando código, testes e mapa de risco |

## 4. Rubrica de Avaliação (10,0 pontos)

- **Rigor Matemático (2,5 pts):** correção das deduções em `docs/fundamentacao_matematica.md`, erro de quadratura, conservação de massa na matriz $A$ e verificação numérica da *backpropagation*.
- **Qualidade Estatística (2,5 pts):** tratamento adequado de dados reais/sintéticos, análise de desbalanceamento de classes, *Brier Score*, precisão/revocação e justificativa do limiar de alerta $	heta$.
- **Engenharia de Software e GitHub (2,5 pts):** código limpo e modular em Python/NumPy, testes passando na CI (GitHub Actions), `README.md` claro e reprodutível.
- **Participação Individual Rastreável (2,5 pts):** histórico equilibrado de *commits*, fechamento de *Issues* e comentários construtivos em *Code Reviews* de colegas de outros cursos.
