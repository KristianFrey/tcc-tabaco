"""Nível 1: métricas por classe e matriz de confusão do modelo final na base TLA (sem treinar nada).

Usa as previsões de teste já salvas pelo treino (previsoes.csv). Cada imagem do TLA está
no teste de exatamente uma partição, então juntar as 5 partições dá as 696 previsões.

Gera:
  results/tabelas/tla_metricas_por_classe.csv : n, precisão, sensibilidade e F1 por classe
  results/tabelas/tla_metricas_por_classe.md  : a mesma tabela, vírgula decimal e 2 casas
  figures/tla_matriz_confusao.png          : matriz de confusão (cor = fração da linha)

As classes seguem a ordem de grupos da Tabela 1 do texto (bactéria, fungos, vírus,
não parasitários, pragas, saudável).

Uso:
    python scripts/tla_metricas_por_classe.py
    python scripts/tla_metricas_por_classe.py --exp 20260922-2107_mobilenet_v2_finetune_final
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from src.metricas import calcular, matriz, por_classe  # noqa: E402

EXP_PADRAO = "20260922-2107_mobilenet_v2_finetune_final"

# Ordem e grupos da Tabela 1 do texto (pastas do TLA)
GRUPOS = [
    ("Bactéria", [1]),
    ("Fungos e oomicetos", [2, 3, 4, 5, 6]),
    ("Vírus", [7, 8, 9, 10]),
    ("Não parasitários", [11, 12, 13]),
    ("Pragas", [14, 15]),
    ("Saudável", [16]),
]
ORDEM = [c for _, classes in GRUPOS for c in classes]
GRUPO_DE = {c: g for g, classes in GRUPOS for c in classes}
SAUDAVEL = 16

VERDE = "#2F6B50"
CM = 1 / 2.54


def carregar_previsoes(pasta_exp: Path) -> pd.DataFrame:
    prev = pd.read_csv(pasta_exp / "previsoes.csv")
    # Confere que as previsões são exatamente o teste de cada partição, sem repetição
    assert prev["arquivo"].is_unique, "imagem repetida nas previsões"
    ## Para cada partição, confere que os arquivos e as classes batem com o teste do fold_n.csv
    for fold, grupo in prev.groupby("fold"):
        split = pd.read_csv(RESULTS_DIR / "splits" / "kfold" / f"fold_{fold}.csv")
        teste = split[split["conjunto"] == "teste"].set_index("arquivo")["classe"]
        g = grupo.set_index("arquivo")["classe_real"]
        assert set(g.index) == set(teste.index), f"fold {fold}: arquivos ≠ teste da partição"
        assert (g.sort_index() == teste.sort_index().astype(int)).all(), f"fold {fold}: rótulos ≠ split"
    return prev


def virgula(x: float, casas: int = 2) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def tabela_por_classe(prev: pd.DataFrame) -> pd.DataFrame:
    ## Volta para 0 a 15 e calcula precisão, recall e F1 de cada classe com as 696 previsões juntas
    y, p = prev["classe_real"] - 1, prev["classe_prevista"] - 1
    ## Põe as classes na ordem dos grupos da Tabela 1 e acrescenta a coluna do grupo
    pc = por_classe(y, p, CLASSES_CURTO).set_index("classe").loc[ORDEM].reset_index()
    pc.insert(0, "grupo", pc["classe"].map(GRUPO_DE))
    pc = pc.rename(columns={"suporte": "n_imagens", "recall": "sensibilidade"})
    return pc[["grupo", "classe", "nome", "n_imagens", "precisao", "sensibilidade", "f1"]]


def tabela_markdown(pc: pd.DataFrame) -> str:
    linhas = ["| Grupo | Classe | Imagens | Precisão | Sensibilidade | F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for r in pc.itertuples():
        linhas.append(f"| {r.grupo} | {r.nome} | {r.n_imagens} | {virgula(r.precisao)} | "
                      f"{virgula(r.sensibilidade)} | {virgula(r.f1)} |")
    return "\n".join(linhas) + "\n"


def f1_medio_por_particao(prev: pd.DataFrame) -> pd.Series:
    """F1 de cada classe calculado em cada partição e depois promediado (para comparação)."""
    f1s = []
    ## F1 de cada classe dentro de cada partição; no fim, a média das 5
    for _, g in prev.groupby("fold"):
        pc = por_classe(g["classe_real"] - 1, g["classe_prevista"] - 1, CLASSES_CURTO)
        f1s.append(pc.set_index("classe")["f1"])
    return pd.concat(f1s, axis=1).mean(axis=1).loc[ORDEM]


def cor_texto(rgb) -> str:
    """Preto ou branco, o que tiver mais contraste com o fundo da célula (WCAG)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.05) else "black"


def figura_matriz(mc: np.ndarray, nomes: list[str], saida: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7.5, "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2})
    n = len(nomes)
    ## A cor de cada célula é a fração da linha: imagens da célula ÷ imagens da classe real
    fracao = mc / mc.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("verde_tcc", ["#FFFFFF", VERDE])

    # Posições fixas em cm: a figura sai com exatamente 16 cm de largura
    larg, esq, lado, barra = 16.0, 3.55, 10.6, 0.25
    base, topo = 3.05, 0.15
    alt = base + lado + topo
    fig = plt.figure(figsize=(larg * CM, alt * CM))
    ax = fig.add_axes([esq / larg, base / alt, lado / larg, lado / alt])
    cax = fig.add_axes([(esq + lado + 0.3) / larg, base / alt, barra / larg, lado / alt])

    im = ax.imshow(fracao, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    ## Escreve a quantidade de imagens nas células que não são zero
    for i in range(n):
        for j in range(n):
            if mc[i, j]:
                ax.text(j, i, str(mc[i, j]), ha="center", va="center", fontsize=7,
                        color=cor_texto(cmap(fracao[i, j])))

    # Grade clara entre células e linhas finas separando os grupos
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="#E3E3E3", linewidth=0.3)
    ax.tick_params(which="minor", length=0)
    limites = np.cumsum([len(c) for _, c in GRUPOS])[:-1] - 0.5
    for b in limites:
        ax.axhline(b, color="#333333", linewidth=0.6)
        ax.axvline(b, color="#333333", linewidth=0.6)

    ax.set_xticks(range(n), nomes, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), nomes)
    ax.set_xlabel("Classe prevista", fontsize=8)
    ax.set_ylabel("Classe real", fontsize=8)

    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7, width=0.5, length=2)
    cb.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    cb.set_label("Fração das imagens da classe real", fontsize=7.5)

    fig.savefig(saida, dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=EXP_PADRAO, help="id do experimento em results/experimentos")
    args = ap.parse_args()
    pasta_exp = RESULTS_DIR / "experimentos" / args.exp

    ## Lê as previsões de teste salvas pelo treino (nada é treinado aqui)
    prev = carregar_previsoes(pasta_exp)
    print(f"Previsões: {len(prev)} imagens, {prev['fold'].nunique()} partições ({args.exp})")

    # Métricas por classe, juntando as 5 partições
    pc = tabela_por_classe(prev)
    ## Grava a tabela por classe (Tabela 7) em csv e md
    tabelas = RESULTS_DIR / "tabelas"
    pc.round(4).to_csv(tabelas / "tla_metricas_por_classe.csv", index=False)
    (tabelas / "tla_metricas_por_classe.md").write_text(tabela_markdown(pc), encoding="utf-8")
    print("\n" + tabela_markdown(pc))

    # Métricas globais: juntando as 696 previsões × média entre partições
    y, p = prev["classe_real"] - 1, prev["classe_prevista"] - 1
    juntas = calcular(y, p)
    ## Métricas de cada partição, para mostrar a média e o desvio ao lado
    mf = pd.read_csv(pasta_exp / "metricas_folds.csv")
    print("Métrica                 | 696 juntas | média das partições (dp)")
    for k, rot in [("acuracia", "Acurácia"), ("f1_macro", "F1 macro"),
                   ("acuracia_balanceada", "Acurácia balanceada")]:
        print(f"{rot:23s} | {virgula(juntas[k], 3):>10s} | "
              f"{virgula(mf[k].mean(), 3)} ({virgula(mf[k].std(ddof=1), 3)})")

    # Os valores por classe salvos pelo treino (por_classe.csv) vêm de qual cálculo?
    salvo = pd.read_csv(pasta_exp / "por_classe.csv").set_index("classe")["f1"].loc[ORDEM]
    media = f1_medio_por_particao(prev)
    juntas_f1 = pc.set_index("classe")["f1"]
    print("\nF1 por classe: juntas × média entre partições × por_classe.csv do treino")
    for c in ORDEM:
        print(f"  {CLASSES_CURTO[str(c)]:22s} {virgula(juntas_f1[c])}  {virgula(media[c])}  "
              f"{virgula(salvo[c])}")
    iguais = np.allclose(salvo.values, juntas_f1.values)
    print(f"por_classe.csv do treino {'=' if iguais else '≠'} cálculo juntando as partições")

    # Matriz de confusão (linhas = real, colunas = prevista), na ordem dos grupos
    idx = [c - 1 for c in ORDEM]
    mc = matriz(y, p)[np.ix_(idx, idx)]
    ## Confere que a matriz é igual à que o treino salvou
    salva = pd.read_csv(pasta_exp / "matriz_confusao.csv", index_col=0).to_numpy()[np.ix_(idx, idx)]
    assert (mc == salva).all(), "matriz difere da matriz_confusao.csv do treino"
    ## Desenha a Figura 16
    nomes = [CLASSES_CURTO[str(c)] for c in ORDEM]
    FIGURES_DIR.mkdir(exist_ok=True)
    saida = FIGURES_DIR / "tla_matriz_confusao.png"
    figura_matriz(mc, nomes, saida)

    # Pares de confusão relevantes
    print("\nPares de confusão com 3 ou mais imagens (real -> previsto):")
    pares = [(mc[i, j], nomes[i], nomes[j]) for i in range(len(ORDEM)) for j in range(len(ORDEM))
             if i != j and mc[i, j] >= 3]
    for q, real, prevista in sorted(pares, key=lambda t: -t[0]):
        print(f"  {real} -> {prevista}: {q}")
    ## Coluna "Saudável": doentes ditas saudáveis; linha "Saudável": saudáveis ditas doentes
    s = ORDEM.index(SAUDAVEL)
    doentes_saud = {nomes[i]: int(mc[i, s]) for i in range(len(ORDEM)) if i != s and mc[i, s]}
    print(f"\nDoentes classificadas como saudáveis: {sum(doentes_saud.values())} {doentes_saud}")
    saud_doentes = {nomes[j]: int(mc[s, j]) for j in range(len(ORDEM)) if j != s and mc[s, j]}
    print(f"Saudáveis classificadas como doentes: {sum(saud_doentes.values())} {saud_doentes}")
    print(f"\nArquivos:\n  {tabelas / 'tla_metricas_por_classe.csv'}\n"
          f"  {tabelas / 'tla_metricas_por_classe.md'}\n  {saida}")


if __name__ == "__main__":
    main()
