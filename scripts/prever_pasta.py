"""Nível 3 (etapa 1) — previsão em pasta sem gabarito.

Classifica todas as imagens de uma pasta com o modelo final e grava um CSV com a
previsão de cada imagem. Não recebe rótulo verdadeiro, não calcula métrica nenhuma,
não compara com nada — só pré-processa e classifica.

Reaproveita as mesmas peças usadas no teste e no Nível 2: o transform de avaliação
(src.transforms.transformacoes) com o mesmo recorte central 3:2 das imagens externas
(src.externo.recortar_3x2), o mesmo carregador de arquitetura (src.modelos.criar_modelo)
e os nomes de classe de src/classe.py. A previsão é a média dos softmax dos 5 modelos
dos folds, o mesmo critério já usado nas avaliações do Nível 2.

Pré-processamento igual ao do scripts/d7_campo.py: orientação EXIF aplicada e foto em pé
girada 90° antes do recorte 3:2.

Regra de resposta: src/resposta.py (classe, grupo de sintoma ou incerto, limiar 0,7
escolhido no Nível 1 e 2). TTA: média também sobre as versões espelhadas (horizontal,
vertical e as duas); --sem-tta desliga. --sem-grupo volta à regra só com classe ou incerto.

Uso:
    python scripts/prever_pasta.py --pasta caminho/para/fotos \\
        --experimento 20260923-1725_mobilenet_v2_finetune_d9c --saida previsoes.csv
    python scripts/prever_pasta.py --pasta caminho/para/fotos --recursivo \\
        --experimento 20260923-1725_mobilenet_v2_finetune_d9c --saida previsoes.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import IMG_EXTS, RESULTS_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.resposta import responder  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


class PastaDataset(Dataset):
    """Imagens já conferidas (listar_imagens): mesma preparação do scripts/d7_campo.py
    (EXIF, foto em pé girada, recorte 3:2) + transform de avaliação."""

    def __init__(self, caminhos: list[Path]):
        self.caminhos = caminhos
        self.transform = transformacoes(treino=False)

    def __len__(self) -> int:
        return len(self.caminhos)

    def __getitem__(self, i: int):
        with Image.open(self.caminhos[i]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        if img.height > img.width:
            img = img.transpose(Image.Transpose.ROTATE_90)
        return self.transform(recortar_3x2(img)), i


def listar_imagens(pasta: Path, recursivo: bool) -> list[Path]:
    """Ordem alfabética pelo caminho relativo. Arquivo que não abre é avisado no
    console e pulado — nunca cai fora da lista em silêncio."""
    candidatos = pasta.rglob("*") if recursivo else pasta.glob("*")
    achados = sorted(
        (f for f in candidatos if f.is_file() and f.suffix.lower() in IMG_EXTS),
        key=lambda f: f.relative_to(pasta).as_posix(),
    )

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


def carregar_modelos(experimento: str, arquitetura: str) -> list[torch.nn.Module]:
    pasta_exp = RESULTS_DIR / "experimentos" / experimento
    pesos = sorted(pasta_exp.glob("modelo_fold*.pt"))
    if not pesos:
        sys.exit(f"Nenhum modelo_fold*.pt em {pasta_exp}. O experimento foi rodado com --salvar-modelo?")
    modelos = []
    for p in pesos:
        m, _ = criar_modelo(arquitetura, N_CLASSES)
        try:
            m.load_state_dict(torch.load(p, map_location="cpu"))
        except RuntimeError as e:
            sys.exit(f"Os pesos de {p} não bateram com a arquitetura '{arquitetura}' "
                      f"(--arquitetura está certo para esse experimento?): {e}")
        m.eval()
        modelos.append(m)
    print(f"{len(modelos)} modelos carregados de {pasta_exp} ({arquitetura})")
    return modelos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, required=True, help="pasta com as fotos a classificar")
    ap.add_argument("--experimento", required=True, help="id em results/experimentos")
    ap.add_argument("--arquitetura", default="mobilenet_v2")
    ap.add_argument("--saida", type=Path, required=True, help="CSV de saída")
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--recursivo", action="store_true", help="procura em subpastas também")
    ap.add_argument("--limiar", type=float, default=0.7,
                    help="confiança mínima para mostrar a classe (abaixo: 'incerto' + sugestões)")
    ap.add_argument("--sem-tta", action="store_true", help="desliga a média com as imagens espelhadas")
    ap.add_argument("--sem-grupo", action="store_true", help="não usa o nível de grupo de sintoma")
    args = ap.parse_args()

    if not args.pasta.is_dir():
        sys.exit(f"Pasta não encontrada: {args.pasta}")

    print(f"Lendo imagens de {args.pasta}{' (recursivo)' if args.recursivo else ''}...")
    imagens = listar_imagens(args.pasta, args.recursivo)
    if not imagens:
        sys.exit(f"Nenhuma imagem legível em {args.pasta}")
    print(f"{len(imagens)} imagem(ns) legível(is)")

    modelos = carregar_modelos(args.experimento, args.arquitetura)

    dl = DataLoader(PastaDataset(imagens), batch_size=args.lote)
    n = len(imagens)
    probs_media = np.zeros((n, N_CLASSES), dtype=np.float32)
    preds_fold = np.zeros((n, len(modelos)), dtype=np.int64)
    print("Classificando...")
    versoes = (lambda x: x,) if args.sem_tta else (
        lambda x: x, lambda x: x.flip(3), lambda x: x.flip(2), lambda x: x.flip(2).flip(3))
    with torch.no_grad():
        for x, idx in dl:
            saidas = torch.stack([torch.stack([torch.softmax(m(v(x)), dim=1) for v in versoes]).mean(0)
                                  for m in modelos])  # [folds, lote, 16]
            probs_media[idx.numpy()] = saidas.mean(0).numpy()
            preds_fold[idx.numpy()] = saidas.argmax(dim=2).T.numpy()

    ordem = np.argsort(-probs_media, axis=1)  # da classe mais provável pra menos, por imagem
    top3 = ordem[:, :3] + 1  # 1..16
    top3_conf = np.take_along_axis(probs_media, ordem[:, :3], axis=1)
    classe_prevista = top3[:, 0]
    concordantes = (preds_fold + 1 == classe_prevista[:, None]).sum(axis=1)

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
    print(f"Respostas (limiar {args.limiar}{', sem TTA' if args.sem_tta else ', com TTA'}):")
    print(saida["resposta"].value_counts().to_string())


if __name__ == "__main__":
    main()
