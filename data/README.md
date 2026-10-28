# Dados

As imagens não estão neste repositório. Para obtê-las, entre em contato com o autor.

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

## Base TLA (Nível 1: treino e teste)

Base TLA (*Tobacco Leaf Abnormality*), descrita em Lin et al. (2024), "A few-shot learning method for tobacco abnormality identification", *Frontiers in Plant Science*, 15:1333236. Usei a versão com as imagens originais, sem o recorte das folhas: 16 categorias e 696 imagens. A numeração das pastas segue a tabela do artigo; os nomes em português são os da Tabela 1 do texto e estão em `src/classe.py`.

| Pasta | Grupo | Nome adotado | Categoria no TLA | Imagens |
|---:|---|---|---|---:|
| 1 | Bactéria | Queima bacteriana | Wildfire | 89 |
| 2 | Fungos e oomicetos | Mancha-marrom | Brown spot | 50 |
| 3 | Fungos e oomicetos | Olho-de-rã | Frog eye | 50 |
| 4 | Fungos e oomicetos | Antracnose | Anthracnose | 8 |
| 5 | Fungos e oomicetos | Mancha-alvo | Target spot | 50 |
| 6 | Fungos e oomicetos | Canela-preta | Black shank | 11 |
| 7 | Vírus | Mosaico-do-fumo | TMV | 66 |
| 8 | Vírus | Mosaico-do-pepino | CMV | 51 |
| 9 | Vírus | Faixa-das-nervuras | PVY | 35 |
| 10 | Vírus | Vira-cabeça | TSWV | 9 |
| 11 | Não parasitários | Ozoniose | Weather fleck | 59 |
| 12 | Não parasitários | Escaldadura | Sunscald | 68 |
| 13 | Não parasitários | Anomalia genética | Genetic abnormality | 9 |
| 14 | Pragas | Traça-da-batata | *P. operculella* | 50 |
| 15 | Pragas | Nematoides-das-galhas | Nematodes | 41 |
| 16 | | Saudável | Healthy | 50 |
| | | **Total** | | **696** |

As contagens são as de `results/tla_inventario_classes.csv` (gerado por `scripts/tla_inventario.py`). A divisão em 5 partições para a validação cruzada está em `results/splits/kfold/` (gerada por `scripts/tla_dividir_particoes.py`, semente 42).

## Conjunto externo (Nível 2)

Dois conjuntos públicos do Roboflow Universe, ambos com licença CC BY 4.0. No texto, eles aparecem como tobacco-v4hx9 e tobacco-disease-classification:

| Pasta | Conjunto | Origem | Imagens |
|---|---|---|---:|
| `externo/v4hx9` | tobacco-v4hx9 | https://universe.roboflow.com/tobacco-kubzs/tobacco-v4hx9 | 2.343 |
| `externo/h7z8y` | tobacco-disease-classification | https://universe.roboflow.com/kristian-frey/tobacco-disease-classification-5q3ei | 442 (uma em `.avif`, que o código não lê) |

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

Antes de usar os conjuntos, `scripts/externo_verificar.py` procurou fotos repetidas dentro de cada um e fotos que também estão no TLA (`results/externo/verificacao/`). Nas classes que têm em comum, os dois conjuntos são quase as mesmas fotos, exportadas por projetos diferentes. Por isso, `scripts/externo_unificar.py` junta os dois, tira as fotos repetidas pelo nome original e divide o resultado ao meio, por classe (`results/splits/externo_unificado.csv`):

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

O modelo final nunca treinou com essas fotos e é avaliado nas 460. A metade "treino" entrou só no treino do modelo complementar (e da versão dele com aumento de dados estilo campo); a metade "teste" serve para comparar os modelos.

## Fotos de lavoura (Nível 3)

São 161 fotos de folhas de tabaco tiradas em lavouras do Rio Grande do Sul (`campo/todas/`). Em `classificacao_fotos_campo/` estão as mesmas fotos, separadas pelo autor em pastas por sintoma; elas servem de referência provisória para `scripts/avaliar_aug_campo.py` e `scripts/avaliar_resposta_grupo.py` até chegar a classificação de um especialista.
