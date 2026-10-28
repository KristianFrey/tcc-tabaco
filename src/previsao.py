"""Uso dos modelos já treinados: carregar os pesos de um experimento e classificar imagens.

Cada experimento tem um modelo por partição (modelo_fold0.pt a modelo_fold4.pt). Fora da
base TLA, a classe de uma imagem sai da média das probabilidades desses cinco modelos.
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps

from src.config import RESULTS_DIR
from src.externo import recortar_3x2
from src.metricas import N_CLASSES
from src.modelos import criar_modelo


def carregar_modelos(experimento: str) -> list[torch.nn.Module]:
    """Os modelos das partições de um experimento, na ordem das partições, prontos para avaliar."""
    pasta = RESULTS_DIR / "experimentos" / experimento
    cfg = json.loads((pasta / "config.json").read_text())
    pesos = sorted(pasta.glob("modelo_fold*.pt"))
    if not pesos:
        sys.exit(f"Nenhum modelo_fold*.pt em {pasta}. Os pesos não estão no repositório "
                 "(o treino salva os pesos com --salvar-modelo).")
    modelos = []
    for p in pesos:
        m, _ = criar_modelo(cfg["arquitetura"], N_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        modelos.append(m)
    print(f"{experimento}: {len(modelos)} modelos ({cfg['arquitetura']})")
    return modelos


def media_softmax(modelos: list, x: torch.Tensor) -> torch.Tensor:
    """Média das probabilidades dos modelos para um lote de imagens."""
    with torch.no_grad():
        return torch.stack([torch.softmax(m(x), dim=1) for m in modelos]).mean(0)


def media_softmax_espelhada(modelos: list, x: torch.Tensor) -> torch.Tensor:
    """Como media_softmax, mas incluindo as versões espelhadas da imagem (horizontal,
    vertical e as duas juntas): média única sobre modelos x 4 versões."""
    with torch.no_grad():
        return torch.stack([torch.softmax(m(v), 1) for m in modelos
                            for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))]).mean(0)


def preparar_foto_campo(caminho: Path) -> tuple[Image.Image, int, int, bool]:
    """Abre uma foto de lavoura com a orientação EXIF, deita a foto se estiver em pé
    (90° no sentido anti-horário) e faz o recorte central 3:2.

    Devolve a imagem, a largura e a altura originais e se ela foi girada.
    """
    with Image.open(caminho) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    largura, altura = img.size
    girada = altura > largura
    if girada:
        img = img.transpose(Image.Transpose.ROTATE_90)
    return recortar_3x2(img), largura, altura, girada
