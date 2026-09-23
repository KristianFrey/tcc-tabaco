# TCC — Classificação Multiclasse de Doenças em Folhas de Tabaco

Trabalho de Conclusão de Curso — Engenharia de Computação, UNISC.
Orientadora: Profa. Dra. Rejane Frozza.

Modelo de classificação multiclasse de doenças em folhas de tabaco (dataset TLA, 16 classes), com transferência de aprendizado e avaliação em três níveis: teste do TLA, dataset externo e imagens de campo rotuladas por especialistas.

## Estrutura

```
data/       dataset (não versionado)
scripts/    scripts de cada etapa
src/        código reutilizável
results/    tabelas e CSVs gerados
figures/    figuras para o texto
docs/       anotações e protocolos
```

## Ambiente (execução local, CPU)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
