"""Grad-CAM nas fotos de campo já classificadas por scripts/prever_pasta.py.

Usa as mesmas peças de scripts/gradcam.py: o recorte 3:2 com a transformação de avaliação, a
última camada convolucional como alvo e o Grad-CAM médio dos 5 modelos do experimento final.

A previsão, a confiança e o número de partições que concordam vêm do CSV de
scripts/prever_pasta.py e só servem para rotular os mapas. Nada é comparado com gabarito e
nenhuma métrica é calculada.

Saídas:
  results/gradcam_campo/*.png  foto original e mapa de cada foto
  figures/gradcam_campo.png    as fotos lado a lado, rotuladas

Uso:
    python scripts/campo_gradcam.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pytorch_grad_cam import GradCAM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gradcam import figura_linhas, mapa_cam, para_uint8, preparar_imagem, sobrepor  # noqa: E402
from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from src.previsao import carregar_modelos  # noqa: E402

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

    modelos = carregar_modelos(args.experimento)
    cams = [GradCAM(model=m, target_layers=[m.features[-1]]) for m in modelos]

    linhas = []
    for n, linha in enumerate(prev.itertuples(), start=1):
        print(f"  [{n}/{len(prev)}] {linha.arquivo} -> {linha.previsao} ({linha.confianca:.0%})")
        disp, entrada = preparar_imagem(Path(linha.caminho), recortar=True)
        overlay = sobrepor(disp, mapa_cam(cams, entrada, int(linha.classe_prevista)))

        base = Path(linha.arquivo).stem
        salvar(f"{base}_original", para_uint8(disp))
        salvar(f"{base}_overlay", overlay)

        titulo = f"{linha.previsao} ({linha.confianca:.0%}) — {int(linha.folds_concordantes)}/5 partições"
        linhas.append([(disp, linha.arquivo, "black"), (overlay, titulo, "black")])

    FIGURES_DIR.mkdir(exist_ok=True)
    figura_linhas(linhas, FIGURES_DIR / "gradcam_campo.png")
    print(f"\nImagens individuais em {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
