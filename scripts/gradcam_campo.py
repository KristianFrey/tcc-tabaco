"""Grad-CAM nas fotos de campo (Nível 3) já classificadas por scripts/prever_pasta.py.

Reaproveita scripts/d8_gradcam.py: mesmo carregamento de modelo, mesmo recorte 3:2 +
transform de avaliação, mesma camada-alvo (última conv) e Grad-CAM médio dos 5 folds
do experimento final — igual ao que já é feito para as imagens externas no D8.

A previsão, a confiança e os folds concordantes já foram calculados por
scripts/prever_pasta.py (results/nivel3_previsoes.csv); aqui só são reaproveitados
para rotular os mapas. Nada é recalculado, nada é comparado com gabarito, nenhuma
métrica é calculada — só os mapas.

Saídas:
  results/gradcam_campo/*.png — overlay + original de cada imagem
  figures/gradcam_campo.png   — as imagens lado a lado, rotuladas

Uso:
    python scripts/gradcam_campo.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d8_gradcam import (FIGURES_DIR, RESULTS_DIR, carregar_modelos, figura_linhas,  # noqa: E402
                        mapa_cam, para_uint8, preparar_imagem, sobrepor)

PASTA_SAIDA = RESULTS_DIR / "gradcam_campo"


def salvar(nome: str, imagem_uint8) -> None:
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    Image.fromarray(imagem_uint8).save(PASTA_SAIDA / f"{nome}.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--previsoes", type=Path, default=RESULTS_DIR / "nivel3_previsoes.csv",
                     help="CSV gerado por scripts/prever_pasta.py")
    ap.add_argument("--experimento", default="20260922-2107_mobilenet_v2_finetune_final")
    args = ap.parse_args()

    if not args.previsoes.exists():
        sys.exit(f"Não encontrei {args.previsoes}. Rode antes o scripts/prever_pasta.py.")
    prev = pd.read_csv(args.previsoes)

    print("Carregando modelos...")
    modelos = carregar_modelos(args.experimento)
    cams = [GradCAM(model=m, target_layers=[m.features[-1]]) for m in modelos.values()]

    linhas = []
    for n, linha in enumerate(prev.itertuples(), start=1):
        print(f"  [{n}/{len(prev)}] {linha.arquivo} -> {linha.previsao} ({linha.confianca:.0%})")
        disp, entrada = preparar_imagem(Path(linha.caminho), recortar=True)
        grayscale = mapa_cam(cams, entrada, int(linha.classe_prevista))
        overlay = sobrepor(disp, grayscale)

        base = Path(linha.arquivo).stem
        salvar(f"{base}_original", para_uint8(disp))
        salvar(f"{base}_overlay", overlay)

        titulo = f"{linha.previsao} ({linha.confianca:.0%}) — {int(linha.folds_concordantes)}/5 folds"
        linhas.append([(disp, linha.arquivo, "black"), (overlay, titulo, "black")])

    FIGURES_DIR.mkdir(exist_ok=True)
    figura_linhas(linhas, FIGURES_DIR / "gradcam_campo.png")
    print(f"\nImagens individuais em {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
