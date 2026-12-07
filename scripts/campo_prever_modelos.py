"""Nível 3: classifica as fotos de lavoura com o modelo final e o complementar. Não treina nada.

Cada modelo é a média das probabilidades dos 5 modelos das partições, como no Nível 2. Cada foto
passa por src.previsao.preparar_foto_campo (orientação EXIF, foto em pé girada 90°, recorte
central 3:2) e pela transformação de avaliação do treino, sem nenhuma transformação aleatória.

Entram as fotos .jpg, .jpeg e .png que estão direto em --pasta, em ordem alfabética.

Saída (--saida): uma linha por foto, com o arquivo, a largura e a altura originais, se a foto
foi girada e, para cada modelo (colunas final_ e complementar_), a classe prevista, a
probabilidade e as 3 classes mais prováveis.

O script não mostra nenhuma previsão na tela, porque a classificação do especialista é feita
sem conhecer as previsões do modelo.

Uso:
    python scripts/campo_prever_modelos.py --pasta data/campo/todas --saida results/campo/previsoes_campo.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.previsao import carregar_modelos, media_softmax, preparar_foto_campo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

MODELOS = {
    "final": "20260922-2107_mobilenet_v2_finetune_final",
    "complementar": "20260923-1725_mobilenet_v2_finetune_complementar",
}
EXTENSOES = {".jpg", ".jpeg", ".png"}
TOP = 3


def preparar_fotos(caminhos: list[Path]):
    """Prepara todas as fotos (preparar_foto_campo e transformação de avaliação) e junta num bloco só.

    Devolve (fotos, larguras, alturas, giradas), na ordem de caminhos.
    """
    tf = transformacoes(treino=False)
    imagens, larguras, alturas, giradas = [], [], [], []
    for c in caminhos:
        img, largura, altura, girada = preparar_foto_campo(c)
        imagens.append(tf(img))
        larguras.append(largura)
        alturas.append(altura)
        giradas.append(girada)
    return torch.stack(imagens), np.array(larguras), np.array(alturas), np.array(giradas)


def listar(pasta: Path) -> list[Path]:
    return sorted(f for f in pasta.iterdir() if f.is_file() and f.suffix.lower() in EXTENSOES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=DATA_DIR / "campo" / "todas")
    ap.add_argument("--saida", type=Path, default=RESULTS_DIR / "campo" / "previsoes_campo.csv")
    args = ap.parse_args()

    if not args.pasta.is_dir():
        sys.exit(f"Pasta não encontrada: {args.pasta}")
    
    ## Carrega a lista de arquivos da pasta
    caminhos = listar(args.pasta)
    if not caminhos:
        sys.exit(f"Nenhuma foto .jpg/.jpeg/.png em {args.pasta}")
    print(f"Fotos: {len(caminhos)} em {args.pasta}")

    ## Carrega as duas arquiteturas, contendo seus 5 modelos estratificados
    conjuntos = {rotulo: carregar_modelos(exp) for rotulo, exp in MODELOS.items()}

    ## Prepara todas as fotos (orientação, giro, recorte 3:2) e junta num bloco só
    x, larguras, alturas, giradas = preparar_fotos(caminhos)

    ## Passa o bloco pelos 5 modelos de cada arquitetura e guarda a média das probabilidades
    probs = {rotulo: media_softmax(modelos, x).numpy() for rotulo, modelos in conjuntos.items()}

    ## Com base nos dados da transformação, começa a montar a lista que será gravada csv depois
    df = pd.DataFrame({
        "arquivo": [c.name for c in caminhos],
        "largura_original": larguras,
        "altura_original": alturas,
        "girada": np.where(giradas, "sim", "não"),
    })
    
    ## Preenche os resultados dos modelos com a lista criada acima
    for rotulo, p in probs.items():
        ordem = np.argsort(-p, axis=1, kind="stable")[:, :TOP]  # 1ª coluna = classe prevista
        nomes = np.vectorize(lambda c: CLASSES_CURTO[str(c + 1)])(ordem)
        top_p = np.take_along_axis(p, ordem, axis=1).round(4)
        df[f"{rotulo}_classe_prevista"] = nomes[:, 0]
        df[f"{rotulo}_prob_prevista"] = top_p[:, 0]
        ### Insere os 3 mais provaveis daquela imagems
        for k in range(TOP):
            df[f"{rotulo}_top{k + 1}"] = nomes[:, k]
            df[f"{rotulo}_prob_top{k + 1}"] = top_p[:, k]

    ## Grava o resultado
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False)
    print(f"\n{len(caminhos)} fotos classificadas pelos modelos: {', '.join(MODELOS)}")
    print(f"Arquivo salvo: {args.saida}")


if __name__ == "__main__":
    main()
