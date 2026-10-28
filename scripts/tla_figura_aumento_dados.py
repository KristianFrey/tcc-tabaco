"""Figura com exemplos de aumento de dados (data augmentation).

Aplica as transformações de treino várias vezes sobre uma mesma imagem e salva
figures/tla_aumento_dados.png (original + 7 variações).

Uso:
    python scripts/tla_figura_aumento_dados.py
    python scripts/tla_figura_aumento_dados.py --imagem 2/nome_do_arquivo.jpg
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import FIGURES_DIR, IMG_EXTS, SEED, TLA_RAW_DIR  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagem", help="caminho relativo a data/tla_raw (ex.: 2/arquivo.jpg)")
    args = ap.parse_args()

    if args.imagem:
        caminho = TLA_RAW_DIR / args.imagem
    else:  # por padrão, uma imagem da mancha-marrom (pasta 2), lesão bem visível
        opcoes = sorted(f for f in (TLA_RAW_DIR / "2").iterdir() if f.suffix.lower() in IMG_EXTS)
        caminho = random.Random(SEED).choice(opcoes)

    torch.manual_seed(SEED)
    base = transformacoes(treino=False, normalizar=False)
    aug = transformacoes(treino=True, normalizar=False)

    with Image.open(caminho) as im:
        img = im.convert("RGB")
    exemplos = [("Original", base(img))] + [(f"Variação {i}", aug(img)) for i in range(1, 8)]

    fig, eixos = plt.subplots(2, 4, figsize=(12, 4.6))
    for ax, (titulo, t) in zip(eixos.flat, exemplos):
        ax.imshow(t.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(titulo, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    saida = FIGURES_DIR / "tla_aumento_dados.png"
    fig.savefig(saida, dpi=300)
    print(f"Imagem usada: {caminho}\nFigura salva: {saida}")


if __name__ == "__main__":
    main()
