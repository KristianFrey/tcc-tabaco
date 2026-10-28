"""Nível 2 — Figura com exemplos da base TLA e do conjunto externo, lado a lado.

Grade 3 x 2: linhas = queima bacteriana, mosaico-do-pepino e canela-preta; colunas =
"Base TLA" (data/tla_raw/<classe>) e "Conjunto externo" (fonte unificada de 460 fotos,
results/splits/externo_unificado.csv). Uma imagem por célula, sorteada com semente fixa
(SEED de src/config.py), na ordem linha a linha, TLA e depois externo — nada é escolhido
a dedo. Cada imagem aparece com o recorte central 3:2 (`recortar_3x2`), que é o que o
modelo recebe.

Saída: figures/fig_nivel2_exemplos.png (16 cm de largura, 300 dpi, Arial, sem título)

Uso:
    python scripts/fig_nivel2_exemplos.py
"""
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, FIGURES_DIR, IMG_EXTS, RESULTS_DIR, SEED, TLA_RAW_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402

CLASSES = [1, 8, 6]  # queima bacteriana, mosaico-do-pepino, canela-preta
COLUNAS = ["Base TLA", "Conjunto externo"]
RAIZES = {"v4hx9": DATA_DIR / "externo" / "v4hx9", "h7z8y": DATA_DIR / "externo" / "h7z8y"}
CM = 1 / 2.54
DPI = 300


def sortear(rng: random.Random) -> list[tuple[Path, Path]]:
    ext = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")
    escolhas = []
    for c in CLASSES:
        tla = sorted(f for f in (TLA_RAW_DIR / str(c)).iterdir() if f.suffix.lower() in IMG_EXTS)
        externas = sorted(RAIZES[o] / a for o, a in ext.loc[ext["classe"] == c, ["origem", "arquivo"]].values)
        escolhas.append((rng.choice(tla), rng.choice(externas)))
    return escolhas


def main() -> None:
    escolhas = sortear(random.Random(SEED))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8})

    # Posições fixas em cm: a figura sai com exatamente 16 cm de largura
    larg, rotulo, vao, topo = 16.0, 0.55, 0.15, 0.5
    cel_w = (larg - rotulo - vao) / 2
    cel_h = cel_w / 1.5
    alt = topo + 3 * cel_h + 2 * vao
    fig = plt.figure(figsize=(larg * CM, alt * CM))
    px_w = int(round(cel_w * CM * DPI))

    for i, (c, caminhos) in enumerate(zip(CLASSES, escolhas)):
        for j, caminho in enumerate(caminhos):
            x0 = rotulo + j * (cel_w + vao)
            y0 = alt - topo - (i + 1) * cel_h - i * vao
            ax = fig.add_axes([x0 / larg, y0 / alt, cel_w / larg, cel_h / alt])
            with Image.open(caminho) as im:
                img = recortar_3x2(im.convert("RGB"))
            img = img.resize((px_w, int(round(px_w / 1.5))), Image.LANCZOS)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if i == 0:
                ax.set_title(COLUNAS[j], fontsize=8, pad=4)
            if j == 0:
                ax.set_ylabel(CLASSES_CURTO[str(c)], fontsize=8, labelpad=4)
            print(f"{CLASSES_CURTO[str(c)]:18s} | {COLUNAS[j]:16s} | {caminho.relative_to(DATA_DIR).as_posix()}")

    FIGURES_DIR.mkdir(exist_ok=True)
    saida = FIGURES_DIR / "fig_nivel2_exemplos.png"
    fig.savefig(saida, dpi=DPI)
    plt.close(fig)
    print(f"Figura salva: {saida}")


if __name__ == "__main__":
    main()
