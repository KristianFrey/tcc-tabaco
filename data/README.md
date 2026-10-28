# Dados

As imagens não estão neste repositório. Para obtê-las, escreva para o autor: kristianfrey11@gmail.com.

Os scripts esperam esta estrutura dentro de `data/` (os caminhos estão em `src/config.py` e `src/externo.py`):

```
data/
├── tla_raw/
│   ├── 1/ ... 16/                uma pasta por classe do TLA
├── externo/
│   ├── v4hx9/                    exportação "Folder Structure" do Roboflow (train/, valid/, test/)
│   └── h7z8y/                    idem
├── campo/todas/                  fotos de lavoura (Nível 3)
└── classificacao_fotos_campo/    as mesmas fotos de lavoura, separadas pelo autor em pastas por sintoma
```

## TLA (Nível 1: treino e teste)

Conjunto de fotos de folhas de tabaco descrito em Lin et al. (2024), "A few-shot learning method for tobacco abnormality identification", *Frontiers in Plant Science*, 15:1333236. Usei a versão organizada em uma pasta por classe, com 16 classes e 696 imagens. A numeração das pastas segue a Tabela 1 do artigo, e os nomes em português estão em `src/classe.py`.

| Pasta | Classe | Imagens |
|---:|---|---:|
| 1 | Queima bacteriana (*Pseudomonas syringae* pv. *tabaci*) | 89 |
| 2 | Mancha-marrom (*Alternaria*) | 50 |
| 3 | Olho-de-rã (*Cercospora nicotianae*) | 50 |
| 4 | Antracnose (*Colletotrichum tabacum*) | 8 |
| 5 | Mancha-alvo | 50 |
| 6 | Canela-preta (*Phytophthora nicotianae*) | 11 |
| 7 | Mosaico-do-fumo (TMV) | 66 |
| 8 | Mosaico-do-pepino (CMV) | 51 |
| 9 | Faixa-das-nervuras (PVY) | 35 |
| 10 | Vira-cabeça (TSWV) | 9 |
| 11 | Ozoniose (*weather fleck*) | 59 |
| 12 | Escaldadura (*sunscald*) | 68 |
| 13 | Anomalia genética | 9 |
| 14 | Traça-da-batata (*Phthorimaea operculella*) | 50 |
| 15 | Nematoides-das-galhas | 41 |
| 16 | Saudável | 50 |
| | **Total** | **696** |

As contagens são as de `results/c2_inventario_classes.csv`. A divisão em 5 partições para a validação cruzada está em `results/splits/kfold/` (gerada por `scripts/c5_divisao.py`, semente 42).

## Conjuntos externos (Nível 2)

Dois conjuntos públicos do Roboflow Universe, ambos com licença CC BY 4.0:

| Pasta | Origem | Imagens |
|---|---|---:|
| `externo/v4hx9` | https://universe.roboflow.com/tobacco-kubzs/tobacco-v4hx9 | 2.343 |
| `externo/h7z8y` | https://universe.roboflow.com/kristian-frey/tobacco-disease-classification-5q3ei | 442 (uma em `.avif`, que o código não lê) |

Só entram na avaliação as classes que existem no TLA. A correspondência está em `src/externo.py` (`MAPEAMENTO`):

| Classe do TLA | v4hx9 | h7z8y |
|---|---|---|
| 1 Queima bacteriana | yehuobing | wildfire |
| 5 Mancha-alvo | | Tagetspot |
| 6 Canela-preta | heijingbing | blackshank |
| 7 Mosaico-do-fumo | putonghuayebing | TMV |
| 8 Mosaico-do-pepino | haungguahuayebing | CMV |
| 9 Faixa-das-nervuras | malingshuYbingdubing | PVY |
| 16 Saudável | | Healthy |

Nas classes que têm em comum, os dois conjuntos são quase as mesmas fotos, exportadas por projetos diferentes. Por isso, `scripts/d9c_unificar.py` junta os dois, tira as fotos repetidas pelo nome original e divide o resultado ao meio, por classe (`results/splits/externo_unificado.csv`):

| Classe | Treino | Teste | Total |
|---|---:|---:|---:|
| 1 Queima bacteriana | 51 | 52 | 103 |
| 5 Mancha-alvo | 2 | 2 | 4 |
| 6 Canela-preta | 18 | 17 | 35 |
| 7 Mosaico-do-fumo | 8 | 9 | 17 |
| 8 Mosaico-do-pepino | 121 | 121 | 242 |
| 9 Faixa-das-nervuras | 23 | 23 | 46 |
| 16 Saudável | 7 | 6 | 13 |
| **Total** | **230** | **230** | **460** |

O modelo final nunca treinou com essas fotos e é avaliado nas 460. A metade "treino" entrou no treino dos modelos D9c e D10. O D9, um teste anterior, treinou com o v4hx9 inteiro.

## Fotos de lavoura (Nível 3)

São 161 fotos de folhas de tabaco tiradas em lavoura (`campo/todas/`). Em `classificacao_fotos_campo/` estão as mesmas fotos, separadas pelo autor em pastas por sintoma; elas servem de referência provisória para `scripts/d10_avaliar.py` e `scripts/d11_resposta_grupo.py` até chegar a classificação de um especialista.
