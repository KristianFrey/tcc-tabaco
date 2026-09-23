"""D3 e D5 — Figuras de resultados de um experimento.

Gera em figures/:
  - <prefixo>_curvas.png : perda de treino e validação por época, um traço por fold,
                           com a mudança de fase (congelada → fine-tuning) marcada
  - <prefixo>_matriz.png : matriz de confusão dos 5 folds somados; cor = percentual
                           da classe real (linha), número = quantidade de imagens

Uso:
    python scripts/figuras_resultados.py --experimento 20260922-0921_mobilenet_v2_finetune_ft
    python scripts/figuras_resultados.py --experimento <id> --prefixo mobilenet_final
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402

DPI = 300


def figura_curvas(log: pd.DataFrame, saida: Path) -> None:
    fig, (ax_p, ax_f) = plt.subplots(1, 2, figsize=(12, 4.2))
    mudanca = []
    for fold, g in log.groupby("fold"):
        g = g.reset_index(drop=True)
        x = np.arange(1, len(g) + 1)
        ax_p.plot(x, g["perda_treino"], color="#4C7A5A", alpha=0.6, lw=1.2,
                  label="Treino" if fold == log["fold"].min() else None)
        ax_p.plot(x, g["perda_val"], color="#C0703A", alpha=0.6, lw=1.2,
                  label="Validação" if fold == log["fold"].min() else None)
        ax_f.plot(x, g["f1_val"], color="#3A6EA5", alpha=0.6, lw=1.2,
                  label=f"Fold {fold}")
        fases = g["fase"].tolist()
        if len(set(fases)) > 1:
            mudanca.append(fases.index(fases[-1]) + 0.5)
    for ax in (ax_p, ax_f):
        for m in mudanca:
            ax.axvline(m, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("Época (acumulada nas duas fases)")
        ax.spines[["top", "right"]].set_visible(False)
    ax_p.set_ylabel("Perda (entropia cruzada ponderada)")
    ax_f.set_ylabel("F1 macro na validação")
    ax_p.legend(frameon=False)
    if mudanca:
        ax_p.text(np.mean(mudanca), ax_p.get_ylim()[1] * 0.95, " início do fine-tuning",
                  fontsize=8, color="gray", va="top")
    fig.tight_layout()
    fig.savefig(saida, dpi=DPI)
    plt.close(fig)


def figura_matriz(mc: pd.DataFrame, saida: Path) -> None:
    valores = mc.values.astype(float)
    percentual = valores / valores.sum(axis=1, keepdims=True)
    n = len(mc)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(percentual, cmap="Greens", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            v = int(valores[i, j])
            if v:
                cor = "white" if percentual[i, j] > 0.6 else "black"
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8, color=cor)
    ax.set_xticks(range(n), mc.columns, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(n), mc.index, fontsize=9)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    barra = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    barra.set_label("Proporção da classe real")
    fig.tight_layout()
    fig.savefig(saida, dpi=DPI)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True)
    ap.add_argument("--prefixo", help="prefixo dos arquivos (padrão: id do experimento)")
    args = ap.parse_args()

    pasta = RESULTS_DIR / "experimentos" / args.experimento
    if not pasta.exists():
        sys.exit(f"Experimento não encontrado: {pasta}")
    prefixo = args.prefixo or args.experimento
    FIGURES_DIR.mkdir(exist_ok=True)

    curvas = FIGURES_DIR / f"{prefixo}_curvas.png"
    matriz = FIGURES_DIR / f"{prefixo}_matriz.png"
    figura_curvas(pd.read_csv(pasta / "log_epocas.csv"), curvas)
    figura_matriz(pd.read_csv(pasta / "matriz_confusao.csv", index_col=0), matriz)
    print(f"Figuras salvas:\n  {curvas}\n  {matriz}")


if __name__ == "__main__":
    main()