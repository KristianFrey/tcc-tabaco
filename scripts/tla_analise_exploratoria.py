"""Análise exploratória da base TLA: figuras para o texto.

Gera em figures/:
  - tla_distribuicao_classes.png : número de imagens por classe (barras horizontais)
  - tla_exemplos_classes.png     : um exemplo de cada classe (grade 4×4)

As figuras saem sem título: no documento, o título vai na legenda (padrão ABNT).

Uso:
    python scripts/tla_analise_exploratoria.py
    python scripts/tla_analise_exploratoria.py --dir caminho/para/tla_raw
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera arquivos sem abrir janela
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import FIGURES_DIR, IMG_EXTS, SEED, TLA_RAW_DIR  # noqa: E402

DPI = 300  # resolução adequada para impressão


def listar_imagens(raiz: Path) -> dict[str, list[Path]]:
    por_classe = {}
    for pasta in sorted((p for p in raiz.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
        imgs = sorted(f for f in pasta.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
        por_classe[pasta.name] = imgs
    return por_classe


def figura_distribuicao(por_classe: dict[str, list[Path]], saida: Path) -> None:
    itens = sorted(por_classe.items(), key=lambda kv: len(kv[1]))  # menor embaixo → maior no topo
    nomes = [CLASSES_CURTO.get(c, c) for c, _ in itens]
    valores = [len(imgs) for _, imgs in itens]

    fig, ax = plt.subplots(figsize=(8, 6))
    barras = ax.barh(nomes, valores, color="#4C7A5A")
    ax.bar_label(barras, padding=3, fontsize=9)
    ax.set_xlabel("Número de imagens")
    ax.set_xlim(0, max(valores) * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)
    fig.tight_layout()
    fig.savefig(saida, dpi=DPI)
    plt.close(fig)


def figura_exemplos(por_classe: dict[str, list[Path]], saida: Path) -> None:
    rng = random.Random(SEED)  # mesma escolha de exemplos a cada execução
    classes = list(por_classe)
    ncols = 4
    nlin = -(-len(classes) // ncols)

    fig, eixos = plt.subplots(nlin, ncols, figsize=(12, 2.4 * nlin))
    for ax in eixos.flat:
        ax.axis("off")
    for ax, classe in zip(eixos.flat, classes):
        caminho = rng.choice(por_classe[classe])
        with Image.open(caminho) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"({classe}) {CLASSES_CURTO.get(classe, classe)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(saida, dpi=DPI)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=TLA_RAW_DIR)
    args = ap.parse_args()

    por_classe = listar_imagens(args.dir)
    if not por_classe:
        sys.exit(f"Nenhuma pasta de classe em {args.dir}")

    FIGURES_DIR.mkdir(exist_ok=True)
    dist = FIGURES_DIR / "tla_distribuicao_classes.png"
    exem = FIGURES_DIR / "tla_exemplos_classes.png"
    figura_distribuicao(por_classe, dist)
    figura_exemplos(por_classe, exem)
    print(f"Figuras salvas:\n  {dist}\n  {exem}")


if __name__ == "__main__":
    main()