# Guia de Contribuição — Squads UFPB

Este repositório segue um fluxo colaborativo para garantir participação ativa e rastreável de todos os cursos (**Matemática**, **Estatística** e **Computação**).

## Fluxo no GitHub

1. **Crie uma Issue** descrevendo a tarefa (ex.: `[MAT] Provar conservação de massa na matriz A`, `[EST] Calibrar limiar de alerta com Brier Score`, `[COMP] Integrar leitor NetCDF do GOES-19`).
2. **Crie uma branch** a partir da `main` com prefixo do curso:
   - `mat/derivacao-backprop`
   - `est/calibracao-probabilidades`
   - `comp/ingestao-goes19`
3. **Faça commits pequenos e descritivos** em português ou inglês.
4. **Abra um Pull Request (PR)** vinculando a Issue (`Closes #12`).
5. **Revisão cruzada obrigatória:** todo PR só pode ser mesclado após:
   - Todos os testes do GitHub Actions (`ci.yml`) passarem;
   - Pelo menos **1 aprovação de um colega de outro curso** (por exemplo, Matemática valida a equação no código de Computação; Estatística valida os gráficos e métricas).

## Padrões de Código

- Núcleo matemático (`calculus_rain.py`, `topography_flow.py`, `ai_model.py`) deve usar apenas `NumPy` e `SciPy`.
- Bibliotecas como `scikit-learn` ou `PyTorch` podem ser usadas como *benchmark* nos testes ou em experimentos avançados de *nowcasting*.
- Toda função pública deve ter *docstring* indicando entradas, saídas e unidades físicas (ex.: `mm/h`, `metros`, `minutos`).
