"""Classifica as fotos de uma pasta e grava um CSV com a previsão e a resposta de cada uma.

Não usa rótulo verdadeiro nem calcula métrica: só prepara as fotos, classifica e aplica a
regra de resposta. Cada foto passa por src.previsao.preparar_foto_campo (orientação EXIF, foto
em pé girada 90°, recorte central 3:2) e pela transformação de avaliação do treino.

A previsão é a média das probabilidades dos 5 modelos do experimento, também sobre as versões
espelhadas da foto (horizontal, vertical e as duas); --sem-tta desliga o espelhamento. A
resposta segue src/resposta.py (classe, grupo da Tabela 1 ou incerto, limiar 0,7); --sem-grupo
usa só classe ou incerto.

Uso:
    python scripts/prever_pasta.py --pasta caminho/das/fotos \\
        --experimento 20260922-2107_mobilenet_v2_finetune_final --saida previsoes.csv
    python scripts/prever_pasta.py --pasta caminho/das/fotos --recursivo \\
        --experimento 20260923-1725_mobilenet_v2_finetune_complementar --saida previsoes.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import IMG_EXTS  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.previsao import carregar_modelos, preparar_foto_campo  # noqa: E402
from src.resposta import responder  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


class Fotos(Dataset):
    def __init__(self, caminhos: list[Path]):
        self.caminhos = caminhos
        self.transform = transformacoes(treino=False)

    def __len__(self) -> int:
        return len(self.caminhos)

    def __getitem__(self, i: int):
        return self.transform(preparar_foto_campo(self.caminhos[i])[0]), i


def listar_imagens(pasta: Path, recursivo: bool) -> list[Path]:
    """Imagens da pasta em ordem alfabética do caminho. Arquivo que não abre é avisado e pulado."""
    candidatos = pasta.rglob("*") if recursivo else pasta.glob("*")
    achados = sorted((f for f in candidatos if f.is_file() and f.suffix.lower() in IMG_EXTS),
                     key=lambda f: f.relative_to(pasta).as_posix())
    validas = []
    for f in achados:
        try:
            with Image.open(f) as im:
                im.convert("RGB")
        except Exception as e:
            print(f"  !! ilegível, pulando: {f} ({e})")
            continue
        validas.append(f)
    return validas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, required=True, help="pasta com as fotos a classificar")
    ap.add_argument("--experimento", required=True, help="id em results/experimentos")
    ap.add_argument("--saida", type=Path, required=True, help="CSV de saída")
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--recursivo", action="store_true", help="procura em subpastas também")
    ap.add_argument("--limiar", type=float, default=0.7,
                    help="confiança mínima para mostrar a classe (abaixo: grupo ou incerto)")
    ap.add_argument("--sem-tta", action="store_true", help="não usa as versões espelhadas da foto")
    ap.add_argument("--sem-grupo", action="store_true", help="não usa o nível de grupo da Tabela 1")
    args = ap.parse_args()

    if not args.pasta.is_dir():
        sys.exit(f"Pasta não encontrada: {args.pasta}")
    print(f"Lendo imagens de {args.pasta}{' (recursivo)' if args.recursivo else ''}...")
    imagens = listar_imagens(args.pasta, args.recursivo)
    if not imagens:
        sys.exit(f"Nenhuma imagem legível em {args.pasta}")
    print(f"{len(imagens)} imagem(ns) legível(is)")

    modelos = carregar_modelos(args.experimento)
    n = len(imagens)
    probs_media = np.zeros((n, N_CLASSES), dtype=np.float32)
    preds_fold = np.zeros((n, len(modelos)), dtype=np.int64)
    versoes = (lambda x: x,) if args.sem_tta else (
        lambda x: x, lambda x: x.flip(3), lambda x: x.flip(2), lambda x: x.flip(2).flip(3))
    print("Classificando...")
    with torch.no_grad():
        for x, idx in DataLoader(Fotos(imagens), batch_size=args.lote):
            saidas = torch.stack([torch.stack([torch.softmax(m(v(x)), dim=1) for v in versoes]).mean(0)
                                  for m in modelos])  # [partições, lote, 16]
            probs_media[idx.numpy()] = saidas.mean(0).numpy()
            preds_fold[idx.numpy()] = saidas.argmax(dim=2).T.numpy()

    ordem = np.argsort(-probs_media, axis=1)  # da classe mais provável para a menos provável
    top3 = ordem[:, :3] + 1  # 1..16
    top3_conf = np.take_along_axis(probs_media, ordem[:, :3], axis=1)
    concordantes = (preds_fold + 1 == top3[:, :1]).sum(axis=1)

    linhas = []
    for i, caminho in enumerate(imagens):
        r = responder(probs_media[i], args.limiar, usar_grupo=not args.sem_grupo)
        linhas.append({
            "arquivo": caminho.relative_to(args.pasta).as_posix(),
            "caminho": str(caminho.resolve()),
            "previsao": CLASSES_CURTO[str(top3[i, 0])],
            "classe_prevista": int(top3[i, 0]),
            "confianca": round(float(top3_conf[i, 0]), 6),
            "segunda_opcao": CLASSES_CURTO[str(top3[i, 1])],
            "confianca_2": round(float(top3_conf[i, 1]), 6),
            "terceira_opcao": CLASSES_CURTO[str(top3[i, 2])],
            "confianca_3": round(float(top3_conf[i, 2]), 6),
            "folds_concordantes": int(concordantes[i]),
            "nivel_resposta": r["nivel"],
            "resposta": r["resposta"],
            "mensagem": r["mensagem"],
        })

    saida = pd.DataFrame(linhas)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    saida.to_csv(args.saida, index=False)
    print(f"\n{len(saida)} previsões salvas em {args.saida}")
    print(f"Respostas (limiar {args.limiar}{', sem espelhamento' if args.sem_tta else ', com espelhamento'}):")
    print(saida["resposta"].value_counts().to_string())


if __name__ == "__main__":
    main()
