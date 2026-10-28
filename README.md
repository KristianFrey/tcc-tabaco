# Aprendizado de Máquina para Classificação de Doenças na Cultura do Tabaco a partir da Análise de Imagens

Este repositório tem o código do meu Trabalho de Conclusão de Curso. Usei redes neurais convolucionais pré-treinadas no ImageNet (transferência de aprendizado) para classificar fotos de folhas de tabaco em 16 classes: 15 tipos de problema (doenças, danos de clima, pragas e anomalia genética) e a folha saudável. O modelo foi avaliado em três níveis: no próprio conjunto de treino (TLA), em fotos de outros conjuntos públicos e em fotos tiradas em lavoura.

## Contexto

- Trabalho de Conclusão de Curso de Engenharia de Computação, Universidade de Santa Cruz do Sul (UNISC), 2026
- Autor: Kristian Frey
- Orientadora: Profa. Dra. Rejane Frozza

## Resultados principais

### Nível 1: teste no TLA

Validação cruzada com 5 partições: cada imagem fica no teste de exatamente uma partição, e os valores são a média ± desvio-padrão entre as partições. Fonte: `results/tabelas/d4_comparacao.md`.

| Arquitetura | Treino | Acurácia | F1 macro | Acurácia balanceada | Tempo de treino (min) |
|---|---|---:|---:|---:|---:|
| MobileNetV2 | só a última camada | 0,820 ± 0,016 | 0,756 ± 0,026 | 0,753 ± 0,028 | 46,3 |
| MobileNetV2 | com ajuste fino | 0,869 ± 0,020 | 0,823 ± 0,039 | 0,825 ± 0,056 | 106,5 |
| EfficientNet-B0 | com ajuste fino | 0,879 ± 0,028 | 0,828 ± 0,062 | 0,832 ± 0,058 | 166,8 |
| ResNet50 | com ajuste fino | 0,884 ± 0,024 | 0,853 ± 0,047 | 0,849 ± 0,048 | 375,6 |

Custo para classificar uma imagem na CPU (fonte: `results/tabelas/d4_custo_inferencia.md`):

| Arquitetura | Parâmetros (milhões) | Arquivo de pesos (MB) | Tempo por imagem (ms) |
|---|---:|---:|---:|
| MobileNetV2 | 2,24 | 9,2 | 44,7 |
| EfficientNet-B0 | 4,03 | 16,4 | 46,2 |
| ResNet50 | 23,54 | 94,5 | 111,7 |

O modelo final registrado é a MobileNetV2 com ajuste fino (`20260922-2107_mobilenet_v2_finetune_final`): acurácia 0,869 ± 0,020 e F1 macro 0,823 ± 0,039 (`results/experimentos/20260922-2107_mobilenet_v2_finetune_final/resumo.json`). As métricas por classe estão em `results/tabelas/nivel1_metricas_por_classe.md` e a matriz de confusão em `figures/fig_nivel1_matriz_confusao.png`.

### Nível 2: fotos de outros conjuntos

São 460 fotos de 7 das classes do TLA, de dois conjuntos públicos do Roboflow, sem repetição (ver `data/README.md`). O modelo final não viu nenhuma delas no treino. Fonte: `results/nivel2/externo_unificado_completo/20260922-2107_mobilenet_v2_finetune_final/resumo.json`.

- Acurácia: 0,209 (balanceada: 0,213)
- Folhas doentes classificadas como alguma doença: 423 de 447 (94,6%)
- Viroses classificadas como alguma virose: 240 de 305 (78,7%)
- Folhas saudáveis reconhecidas: 4 de 13

A acurácia cai de 0,869 no TLA para 0,209 nessas fotos, que foram tiradas em outras condições.

Também treinei um segundo modelo, o D9c (`20260923-1725_mobilenet_v2_finetune_d9c`), com o TLA e a metade "treino" dessas fotos. Na outra metade (230 fotos), a acurácia passa de 0,235 com o modelo final para 0,713 com o D9c (`results/nivel2/externo_unificado/resumo_comparacao.csv`). No TLA, o D9c fica com acurácia 0,822 ± 0,043 e F1 macro 0,763 ± 0,063 (`results/experimentos/20260923-1725_mobilenet_v2_finetune_d9c/resumo.json`).

<!-- preencher: qual dos dois modelos o sistema vai usar, depois da decisão com a orientadora -->

### Nível 3: fotos de lavoura

<!-- preencher: resultado do Nível 3, depois da classificação das fotos pelo especialista -->

## Estrutura de pastas

```
├── data/                  imagens (não estão no repositório; ver data/README.md)
├── src/                   código usado pelos scripts: dataset, transformações, modelos, métricas e regra de resposta
├── scripts/               um script para cada etapa (treino, avaliação, tabelas e figuras)
├── results/
│   ├── splits/            divisão das imagens em treino, validação e teste
│   ├── experimentos/      uma pasta por experimento: configuração, log das épocas, métricas e previsões
│   ├── experimentos.csv   resumo de todos os experimentos
│   ├── tabelas/           tabelas usadas no texto
│   ├── externo/, nivel2/, nivel2_blocos/   verificação e avaliação dos conjuntos externos
│   └── gradcam/selecao.csv                 imagens sorteadas para os mapas Grad-CAM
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

O treino tem duas fases em cada uma das 5 partições: primeiro só a última camada (até 30 épocas), depois a rede inteira (ajuste fino, até 20 épocas), com parada antecipada pela perda na validação. Cada execução cria uma pasta em `results/experimentos/` e acrescenta uma linha em `results/experimentos.csv`. Na minha CPU, o modelo final levou cerca de 2 horas. O D9c foi treinado com os mesmos argumentos mais `--extra-unificado` (e `--tag d9c`).

A divisão em partições já está em `results/splits/` e não precisa ser refeita. Se precisar, ela é gerada por `python scripts/c5_divisao.py`.

**Avaliação.**

```bash
# tabela do Nível 1 com as quatro configurações comparadas
python scripts/comparar.py --experimentos 20260922-0829_mobilenet_v2_congelado_baseline 20260922-0921_mobilenet_v2_finetune_ft 20260922-1113_efficientnet_b0_finetune_ft 20260922-1404_resnet50_finetune_ft

# métricas por classe e matriz de confusão do modelo final (usa as previsões já salvas)
python scripts/nivel1_metricas_matriz.py

# Nível 2 com o modelo final, nas 460 fotos externas
python scripts/d9c_nivel2_definitivo.py --experimento 20260922-2107_mobilenet_v2_finetune_final
```

**Classificar fotos.** O script recebe uma pasta e grava um CSV com a classe prevista e a confiança de cada foto:

```bash
python scripts/prever_pasta.py --pasta caminho/das/fotos --experimento 20260922-2107_mobilenet_v2_finetune_final --saida previsoes.csv
```

A previsão é a média dos 5 modelos do experimento (um por partição), aplicada à foto original e às versões espelhadas. A resposta segue a regra de `src/resposta.py`: se a confiança na classe mais provável for de pelo menos 0,7, o sistema mostra a classe; senão, se o grupo de sintoma dessa classe somar pelo menos 0,7, mostra o grupo; senão, informa que não conseguiu identificar e lista as 3 classes mais prováveis.

Os pesos treinados não estão no repositório. Para usá-los sem treinar de novo, escreva para o autor. Os arquivos `modelo_fold0.pt` a `modelo_fold4.pt` vão em `results/experimentos/<id do experimento>/`.

### Scripts

Os prefixos `c` e `d` nos nomes dos scripts e das tabelas seguem a numeração das etapas do plano de trabalho.

| Etapa | Script | O que faz |
|---|---|---|
| Preparação | `c1_teste_ambiente.py` | confere o ambiente e estima o tempo de treino na CPU |
| | `c2_inventario.py` | conta as imagens do TLA por classe e procura duplicatas |
| | `c4_analise_exploratoria.py` | figuras com a distribuição das classes e um exemplo de cada |
| | `c5_divisao.py` | divide o TLA em 5 partições estratificadas |
| | `c7_figura_augmentation.py` | figura com exemplos de data augmentation |
| | `c10_verificar_externo.py` | procura duplicatas nos conjuntos externos e sobreposição com o TLA |
| Nível 1 | `treinar.py` | treino com validação cruzada |
| | `comparar.py` | tabela comparativa dos experimentos |
| | `custo_inferencia.py` | tamanho e tempo de inferência de cada arquitetura |
| | `gerar_figura.py`, `gerar_figura_curvas_particao.py` | curvas de treino e matriz de confusão |
| | `nivel1_metricas_matriz.py` | métricas por classe e matriz de confusão do modelo final |
| Nível 2 | `d6_nivel2.py` | avaliação em cada conjunto externo separado e manifesto das imagens |
| | `d6_checagem.py` | confere se os modelos salvos reproduzem a acurácia do treino |
| | `d6b_blocos.py`, `d6b_blocos_unificado.py` | teste com a foto dividida em blocos |
| | `d9c_unificar.py` | junta e deduplica os dois conjuntos externos |
| | `d9c_avaliar.py` | compara o modelo final e o D9c na metade de teste |
| | `d9c_nivel2_definitivo.py` | avaliação nas 460 fotos externas |
| | `tabelas_nivel2.py`, `fig_nivel2_exemplos.py` | tabelas e figura do Nível 2 |
| Grad-CAM | `d8_gradcam.py`, `gradcam_campo.py` | mapas que mostram as regiões da foto que mais pesaram na decisão |
| Nível 3 | `d7_campo.py` | previsões dos modelos nas fotos de lavoura |
| | `d10_avaliar.py` | compara o D9c com o D10 (D9c com augmentation que imita foto de campo e label smoothing) |
| | `d11_resposta_grupo.py` | avalia a regra de resposta com grupos de sintoma |
| | `prever_pasta.py` | classifica as fotos de uma pasta |
| Conferência | `checar_csvs.py` | confere nomes de classe e totais em todos os CSVs de resultado |

As tabelas `results/tabelas/d9_*.csv` foram montadas à parte e não têm script neste repositório.

## Dataset

As imagens não estão no repositório. A origem, as classes e a quantidade de imagens de cada conjunto estão em [`data/README.md`](data/README.md). Para obter as imagens, escreva para kristianfrey11@gmail.com.

## Licença

Este repositório ainda não tem licença definida. Os conjuntos externos usados no Nível 2 têm licença CC BY 4.0.
