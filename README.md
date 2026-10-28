# Visão Computacional Aplicada à Agricultura: Classificação Multiclasse de Doenças em Folhas de Tabaco por Aprendizado Profundo

Este repositório tem o código do meu Trabalho de Conclusão de Curso. Usei redes neurais convolucionais pré-treinadas no ImageNet (transferência de aprendizado) para classificar fotos de folhas de tabaco nas 16 categorias da base TLA: 15 anomalias (uma doença bacteriana, cinco doenças causadas por fungos e oomicetos, quatro viroses, três distúrbios não parasitários e dois danos de pragas) e a folha saudável. O modelo foi avaliado em três níveis, cada um mais distante das fotos de treino: a própria base TLA, um conjunto externo de fotos públicas e fotografias tiradas em lavouras do Rio Grande do Sul.

## Contexto

- Trabalho de Conclusão de Curso de Engenharia de Computação, Universidade de Santa Cruz do Sul (UNISC), 2026
- Autor: Kristian Antônio Frey
- Orientadora: Profa. Dra. Rejane Frozza

## Resultados

### Nível 1: base TLA

Validação cruzada estratificada com 5 partições: cada imagem fica no teste de exatamente uma partição. Os valores são a média ± desvio-padrão entre as partições (`results/tabelas/tla_comparacao_arquiteturas.md`).

| Arquitetura | Treino | Acurácia | F1 macro | Acurácia balanceada | Tempo de treino (min) |
|---|---|---:|---:|---:|---:|
| MobileNetV2 | base congelada | 0,820 ± 0,016 | 0,756 ± 0,026 | 0,753 ± 0,028 | 46,3 |
| MobileNetV2 | ajuste fino | 0,869 ± 0,020 | 0,823 ± 0,039 | 0,825 ± 0,056 | 106,5 |
| EfficientNet-B0 | ajuste fino | 0,879 ± 0,028 | 0,828 ± 0,062 | 0,832 ± 0,058 | 166,8 |
| ResNet50 | ajuste fino | 0,884 ± 0,024 | 0,853 ± 0,047 | 0,849 ± 0,048 | 375,6 |

Custo para classificar uma imagem na CPU (`results/tabelas/custo_inferencia.md`):

| Arquitetura | Parâmetros (milhões) | Tamanho do modelo (MB) | Tempo por imagem (ms) |
|---|---:|---:|---:|
| MobileNetV2 | 2,24 | 9,2 | 44,7 |
| EfficientNet-B0 | 4,03 | 16,4 | 46,2 |
| ResNet50 | 23,54 | 94,5 | 111,7 |

Escolhi a MobileNetV2 com ajuste fino como modelo final (`20260922-2107_mobilenet_v2_finetune_final`): o F1 macro ficou próximo do das outras duas arquiteturas, com o menor modelo e o menor tempo por imagem.

Juntando as previsões de teste das 5 partições (as 696 imagens), o modelo final acerta 605: acurácia 0,869 e F1 macro 0,835. Esse F1 é calculado com as 696 previsões juntas; o 0,823 da tabela acima é a média do F1 de cada partição. As métricas por classe estão em `results/tabelas/tla_metricas_por_classe.md` e a matriz de confusão em `figures/tla_matriz_confusao.png`.

### Nível 2: conjunto externo

São 460 fotos de 7 das classes do TLA, de dois conjuntos públicos do Roboflow reunidos e sem fotos repetidas (ver `data/README.md`). O modelo final não treinou com nenhuma delas (`results/externo/avaliacao/20260922-2107_mobilenet_v2_finetune_final/resumo.json`):

- Acurácia: 0,209 (balanceada: 0,212)
- Folhas doentes classificadas como alguma doença: 423 de 447 (94,6%)
- Viroses classificadas como alguma virose: 240 de 305 (78,7%)
- Folhas saudáveis reconhecidas: 4 de 13

A acurácia cai de 0,869 na base TLA para 0,209 nessas fotos, que foram tiradas por outras pessoas e em outras condições. A classe mais prevista foi o vira-cabeça (95 das 460 fotos), que nem aparece no conjunto externo.

Para testar se o enquadramento explicava a queda (o TLA mostra uma folha de perto; as fotos externas, muitas vezes, a planta inteira), dividi cada foto em blocos com a proporção das fotos do TLA. Não melhorou: a acurácia foi de 0,196 com a média dos blocos e 0,187 com o bloco mais confiante (`results/externo/enquadramento/`).

### Experimento complementar

Treinei também um modelo complementar (`20260923-1725_mobilenet_v2_finetune_complementar`), com o TLA mais a metade "treino" das 460 fotos externas. A outra metade (230 fotos) não entrou no treino de nenhum dos dois modelos (`results/externo/final_vs_complementar/`):

| Modelo | Acurácia na metade de teste do conjunto externo | F1 macro no TLA (696 previsões juntas) | F1 macro no TLA (média das partições) |
|---|---:|---:|---:|
| Final (só TLA) | 0,235 | 0,835 | 0,823 ± 0,039 |
| Complementar (TLA + externo) | 0,713 | 0,787 | 0,763 ± 0,063 |

### Nível 3: fotos de lavoura

A avaliação nas fotografias de lavoura ainda não terminou: falta a classificação das fotos por um especialista, que vai servir de gabarito.

## Onde estão as tabelas e figuras do texto

A numeração é a da versão do texto de 28/10/2026.

| No texto | Arquivo | Script |
|---|---|---|
| Figura 12: distribuição das imagens por classe | `figures/tla_distribuicao_classes.png` | `tla_analise_exploratoria.py` |
| Figura 13: um exemplo de cada classe | `figures/tla_exemplos_classes.png` | `tla_analise_exploratoria.py` |
| Figura 14: exemplos de aumento de dados | `figures/tla_aumento_dados.png` | `tla_figura_aumento_dados.py` |
| Figura 15: curvas do treino da MobileNetV2 | `figures/tla_curvas_treino_particao1.png` | `tla_figura_curvas.py` |
| Tabela 5: desempenho das arquiteturas | `results/tabelas/tla_comparacao_arquiteturas.md` | `comparar_arquiteturas.py` |
| Tabela 6: tamanho e tempo das arquiteturas | `results/tabelas/custo_inferencia.md` | `custo_inferencia.py` |
| Tabela 7: métricas por classe do modelo final | `results/tabelas/tla_metricas_por_classe.md` | `tla_metricas_por_classe.py` |
| Figura 16: matriz de confusão do modelo final | `figures/tla_matriz_confusao.png` | `tla_metricas_por_classe.py` |
| Tabela 8: sensibilidade por classe nos Níveis 1 e 2 | `results/tabelas/tla_metricas_por_classe.md` e `results/tabelas/externo_por_classe.md` | `externo_tabelas.py` |
| Tabela 9: modelo original e complementar | `results/externo/final_vs_complementar/resumo_comparacao.csv` | `externo_comparar_complementar.py` |

## Estrutura de pastas

Os nomes dos scripts e dos resultados começam pela base usada: `tla_` (base TLA, Nível 1), `externo_` (conjunto externo, Nível 2) e `campo_` (fotos de lavoura, Nível 3).

```
├── data/                  imagens (não estão no repositório; ver data/README.md)
├── src/                   código usado pelos scripts: dataset, transformações, modelos, métricas, previsão e regra de resposta
├── scripts/               um script para cada etapa (ver a tabela abaixo)
├── results/
│   ├── splits/            partições do TLA e as duas metades do conjunto externo
│   ├── experimentos/      uma pasta por treino: configuração, histórico das épocas, métricas e previsões
│   ├── experimentos.csv   planilha com todos os treinos
│   ├── tla_*.csv          inventário da base TLA
│   ├── externo/           verificação dos conjuntos externos, avaliação, teste de enquadramento e comparação com o modelo complementar
│   ├── tabelas/           tabelas usadas no texto
│   └── gradcam/selecao.csv  imagens sorteadas para os mapas Grad-CAM
├── figures/               figuras usadas no texto
└── requirements.txt
```

Ficaram fora do repositório as imagens, os pesos treinados (`.pt`), os mapas Grad-CAM de cada imagem e os resultados das fotos de lavoura.

## Requisitos

- Python 3.13 (usei a 3.13.14)
- Só CPU; não é preciso GPU
- As bibliotecas do `requirements.txt`: PyTorch 2.14 e torchvision 0.29 (versão CPU), numpy, pandas, scikit-learn, matplotlib, Pillow, tqdm e grad-cam

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux ou macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Como rodar

Rode os comandos a partir da pasta raiz do projeto, com as imagens em `data/` (ver `data/README.md`).

**Treino.** O modelo final foi treinado com:

```bash
python scripts/treinar.py --arquitetura mobilenet_v2 --epocas-ft 20 --salvar-modelo --tag final
```

Em cada uma das 5 partições, o treino tem duas fases: primeiro só a nova camada de saída, com a base congelada (até 30 épocas), depois a rede inteira (ajuste fino, até 20 épocas). Cada fase para quando a perda na validação deixa de cair por 5 épocas. Cada execução cria uma pasta em `results/experimentos/` e acrescenta uma linha em `results/experimentos.csv`. Na minha CPU, o modelo final levou cerca de 2 horas. O modelo complementar foi treinado com os mesmos argumentos mais `--com-externo` (e `--tag complementar`).

A divisão em partições já está em `results/splits/` e não precisa ser refeita. Se precisar, ela é gerada por `python scripts/tla_dividir_particoes.py`.

**Avaliação.**

```bash
# Nível 1: tabela das quatro configurações comparadas
python scripts/comparar_arquiteturas.py --experimentos 20260922-0829_mobilenet_v2_congelado_baseline 20260922-0921_mobilenet_v2_finetune_ft 20260922-1113_efficientnet_b0_finetune_ft 20260922-1404_resnet50_finetune_ft

# Nível 1: métricas por classe e matriz de confusão do modelo final (usa as previsões já salvas)
python scripts/tla_metricas_por_classe.py

# Nível 2: modelo final nas 460 fotos externas
python scripts/externo_avaliar.py

# Experimento complementar: final e complementar na metade de teste do conjunto externo
python scripts/externo_comparar_complementar.py
```

**Classificar fotos.** O script recebe uma pasta e grava um CSV com a classe prevista e a confiança de cada foto:

```bash
python scripts/prever_pasta.py --pasta caminho/das/fotos --experimento 20260922-2107_mobilenet_v2_finetune_final --saida previsoes.csv
```

A previsão é a média dos 5 modelos do experimento (um por partição), aplicada à foto original e às versões espelhadas. A resposta segue a regra de `src/resposta.py`: se a confiança na classe mais provável for de pelo menos 0,7, o sistema mostra a classe; senão, se o grupo de sintoma dessa classe somar pelo menos 0,7, mostra o grupo; senão, informa que não conseguiu identificar e lista as 3 classes mais prováveis.

Os pesos treinados não estão no repositório. Para usá-los sem treinar de novo, entre em contato com o autor. Os arquivos `modelo_fold0.pt` a `modelo_fold4.pt` vão em `results/experimentos/<id do experimento>/`.

### Scripts

| Etapa | Script | O que faz |
|---|---|---|
| Base TLA | `teste_ambiente.py` | confere o ambiente e estima o tempo de treino na CPU |
| | `tla_inventario.py` | conta as imagens por classe e procura duplicatas |
| | `tla_analise_exploratoria.py` | figuras com a distribuição das classes e um exemplo de cada |
| | `tla_dividir_particoes.py` | divide o TLA em 5 partições estratificadas |
| | `tla_figura_aumento_dados.py` | figura com exemplos de aumento de dados |
| | `treinar.py` | treino com validação cruzada |
| | `comparar_arquiteturas.py` | tabela comparativa dos experimentos |
| | `custo_inferencia.py` | tamanho e tempo por imagem de cada arquitetura |
| | `tla_figura_curvas.py` | curvas de perda e F1 de uma partição do treino |
| | `tla_metricas_por_classe.py` | métricas por classe e matriz de confusão do modelo final |
| Conjunto externo | `externo_verificar.py` | procura fotos repetidas em cada conjunto e fotos que também estão no TLA |
| | `externo_unificar.py` | reúne os dois conjuntos, tira as repetidas e divide em duas metades |
| | `externo_avaliar.py` | avaliação de um modelo nas 460 fotos |
| | `externo_enquadramento.py` | teste com cada foto dividida em blocos |
| | `externo_comparar_complementar.py` | modelo final e complementar na metade de teste |
| | `externo_tabelas.py` | tabelas do Nível 2 |
| | `externo_figura_exemplos.py` | figura com fotos do TLA e do conjunto externo lado a lado |
| | `checar_modelos_salvos.py` | confere se os pesos salvos reproduzem a acurácia do treino |
| Fotos de lavoura | `campo_prever_modelos.py` | previsões do modelo final e do complementar nas fotos de lavoura |
| | `avaliar_aug_campo.py` | compara o complementar com uma versão treinada com aumento de dados que imita fotos de lavoura |
| | `avaliar_resposta_grupo.py` | avalia a regra de resposta com grupos de sintoma |
| | `prever_pasta.py` | classifica as fotos de uma pasta |
| Grad-CAM | `gradcam.py`, `campo_gradcam.py` | mapas que mostram as regiões da foto que mais pesaram na decisão |
| Conferência | `checar_csvs.py` | confere nomes de classe e totais em todos os CSVs de resultado |

`avaliar_aug_campo.py` e `avaliar_resposta_grupo.py` fazem parte do Nível 3 e ainda usam uma classificação provisória das fotos de lavoura, feita pelo autor, até chegar a do especialista.

## Dataset

As imagens não estão no repositório. A origem, as classes e a quantidade de imagens de cada conjunto estão em [`data/README.md`](data/README.md). Para obter as imagens, entre em contato com o autor.

## Licença

Este repositório ainda não tem licença definida. Os conjuntos externos usados no Nível 2 têm licença CC BY 4.0.
