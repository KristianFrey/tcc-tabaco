"""Curvas de treinamento de uma única partição, para o texto.

A figura de gerar_figura.py sobrepõe as 5 partições; esta mostra só uma, lida dos
históricos já salvos (log_epocas.csv). Nada é treinado de novo.

Sem --particao, usa a partição cujo F1 macro de teste (metricas_folds.csv) é o mais
próximo da média das 5. O número da partição é o do código (fold_0 … fold_4).

Gera em figures/:
  - fig15_curvas_mobilenetv2_particao<N>.png : perda de treino e de validação (esquerda) e
    F1 macro na validação (direita), com a época contínua nas duas fases, a fase 1
    sombreada e, em cada fase, a época cujos pesos o treino manteve marcada com um ponto

Uso:
    python scripts/gerar_figura_curvas_particao.py
    python scripts/gerar_figura_curvas_particao.py --experimento <id> --particao 1
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402

EXPERIMENTO = "20260922-2107_mobilenet_v2_finetune_final"
DPI = 300
CM = 1 / 2.54
LARGURA, ALTURA = 16 * CM, 6.5 * CM
COR_TREINO, COR_VAL = "#33475B", "#2F6B50"
TRACEJADO = (0, (4, 2))
FASES = {"congelada": "Fase 1:\nbase congelada", "finetune": "Fase 2:\najuste fino"}
TOL = 1e-4  # mesma tolerância de treinar_fase (treinar.py) para contar uma melhora

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.fontsize": 8,
})
VIRGULA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def escolher_particao(metricas: pd.DataFrame) -> int:
    media = metricas["f1_macro"].mean()
    print(f"F1 macro de teste por partição (média {media:.3f}):")
    for _, r in metricas.iterrows():
        print(f"  partição {int(r['fold'])}: {r['f1_macro']:.3f} (diferença {r['f1_macro'] - media:+.3f})")
    return int(metricas.loc[(metricas["f1_macro"] - media).abs().idxmin(), "fold"])


def epoca_mantida(perdas_val: pd.Series) -> int:
    """Índice da época cujo estado treinar_fase restaura: a última que melhorou a perda de
    validação em mais de TOL."""
    melhor, idx = math.inf, perdas_val.index[0]
    for i, v in perdas_val.items():
        if v < melhor - TOL:
            melhor, idx = v, i
    return idx


def resumir(g: pd.DataFrame, cfg: dict) -> None:
    limites = {"congelada": cfg["epocas_cong"], "finetune": cfg["epocas_ft"]}
    for fase, d in g.groupby("fase", sort=False):
        n = len(d)
        motivo = "limite de épocas" if n >= limites[fase] else "parada antecipada"
        b_p, b_f = d["perda_val"].idxmin(), d["f1_val"].idxmax()
        print(f"  {FASES[fase].replace(chr(10), ' ')}: {n} épocas (limite {limites[fase]}, {motivo}); "
              f"melhor perda val {d.at[b_p, 'perda_val']:.4f} (época {d.at[b_p, 'epoca']}); "
              f"melhor F1 val {d.at[b_f, 'f1_val']:.4f} (época {d.at[b_f, 'epoca']}); "
              f"pesos mantidos da época {d.at[epoca_mantida(d['perda_val']), 'epoca']}")
    f1, f2 = g[g["fase"] == "congelada"], g[g["fase"] == "finetune"]
    if len(f2):
        print(f"  perda de treino: última época da fase 1 {f1['perda_treino'].iloc[-1]:.4f}; "
              f"primeira época da fase 2 {f2['perda_treino'].iloc[0]:.4f}")


def figura_curvas(g: pd.DataFrame, saida: Path) -> None:
    g = g.assign(x=range(1, len(g) + 1))
    troca = (g["fase"] == "congelada").sum() + 0.5
    x_fim = len(g) + 0.5

    fig, (ax_p, ax_f) = plt.subplots(1, 2, figsize=(LARGURA, ALTURA))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.165, top=0.85, wspace=0.27)

    for ax in (ax_p, ax_f):
        ax.axvspan(0.5, troca, color="#EFEFEF", lw=0, zorder=0)
        ax.axvline(troca, color="#7F7F7F", lw=0.8, zorder=1)
        ax.grid(color="#DADADA", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(0.5, x_fim)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_major_formatter(VIRGULA)
        ax.set_xlabel("Época")
        ax.spines[["top", "right"]].set_visible(False)
        topo = blended_transform_factory(ax.transData, ax.transAxes)
        for (ini, fim), rotulo in zip([(0.5, troca), (troca, x_fim)], FASES.values()):
            ax.text((ini + fim) / 2, 1.03, rotulo, transform=topo, ha="center", va="bottom",
                    linespacing=1.15)

    # cada fase é um traço separado: a fase 2 parte dos pesos mantidos da fase 1, não da última época
    for i, (_, d) in enumerate(g.groupby("fase", sort=False)):
        ax_p.plot(d["x"], d["perda_treino"], color=COR_TREINO, lw=1.2, label="Treino" if i == 0 else None)
        ax_p.plot(d["x"], d["perda_val"], color=COR_VAL, lw=1.2, ls=TRACEJADO,
                  label="Validação" if i == 0 else None)
        ax_f.plot(d["x"], d["f1_val"], color=COR_VAL, lw=1.2, ls=TRACEJADO)

    mantidas = g.loc[[epoca_mantida(d["perda_val"]) for _, d in g.groupby("fase", sort=False)]]
    ponto = dict(ls="none", marker="o", ms=4.5, mfc=COR_VAL, mec="white", mew=0.7, zorder=4)
    ax_p.plot(mantidas["x"], mantidas["perda_val"], label="Pesos mantidos", **ponto)
    ax_f.plot(mantidas["x"], mantidas["f1_val"], **ponto)

    ax_p.set_ylim(0, g[["perda_treino", "perda_val"]].max().max() * 1.05)
    ax_p.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_p.set_ylabel("Perda (entropia cruzada ponderada)")
    # legenda no alto da fase 1, à esquerda da troca de fase, onde as curvas já desceram
    ax_p.legend(loc="upper right", bbox_to_anchor=((troca - 1.5) / (x_fim - 0.5), 1.0),
                frameon=False, handlelength=2.6)

    ax_f.set_ylim(max(0, math.floor(g["f1_val"].min() * 10) / 10 - 0.05),
                  min(1, math.ceil(g["f1_val"].max() * 10) / 10 + 0.05))
    ax_f.yaxis.set_major_locator(MultipleLocator(0.1))
    ax_f.set_ylabel("F1 macro na validação")

    fig.savefig(saida, dpi=DPI)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", default=EXPERIMENTO)
    ap.add_argument("--particao", type=int, help="padrão: F1 macro de teste mais próximo da média")
    args = ap.parse_args()

    pasta = RESULTS_DIR / "experimentos" / args.experimento
    if not pasta.exists():
        sys.exit(f"Experimento não encontrado: {pasta}")
    cfg = json.loads((pasta / "config.json").read_text())
    log = pd.read_csv(pasta / "log_epocas.csv")

    particao = escolher_particao(pd.read_csv(pasta / "metricas_folds.csv"))
    if args.particao is not None:
        particao = args.particao
    g = log[log["fold"] == particao].reset_index(drop=True)
    if g.empty:
        sys.exit(f"Partição {particao} não está em {pasta / 'log_epocas.csv'}")
    print(f"\nPartição usada: {particao}")
    resumir(g, cfg)

    FIGURES_DIR.mkdir(exist_ok=True)
    saida = FIGURES_DIR / f"fig15_curvas_mobilenetv2_particao{particao}.png"
    figura_curvas(g, saida)
    print(f"\nFigura salva: {saida}")


if __name__ == "__main__":
    main()
