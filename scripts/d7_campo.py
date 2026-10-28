"""D7 — Nível 3: roda os modelos já treinados nas fotos de campo. Não treina nada.

Modelos (cada um = média das probabilidades dos 5 modelos das partições):
  principal: 20260922-2107_mobilenet_v2_finetune_final
  d9c:       20260923-1725_mobilenet_v2_finetune_d9c
O carregamento é o de scripts/d9c_avaliar.py (carregar_modelos) e a média dos softmax é a
mesma expressão de d9c_avaliar.py e d9c_nivel2_definitivo.py, para o procedimento ser
idêntico ao do Nível 2.

Pré-processamento (regra fixa, definida antes de ver resultados):
  1. abre com PIL, aplica ImageOps.exif_transpose e converte para RGB (há PNGs);
  2. se a foto estiver em pé (altura > largura), gira 90° no sentido anti-horário para
     deixá-la deitada;
  3. recorte central 3:2 (src.externo.recortar_3x2) e o transform de avaliação do treino
     (src.transforms.transformacoes(treino=False): 336 x 224, normalização da ImageNet).
  Nenhuma transformação aleatória.

Entram as fotos .jpg, .jpeg e .png que estão direto em --pasta (sem subpastas), em ordem
alfabética. Outros arquivos são listados no console e ignorados.

Saída (--saida): uma linha por foto, com
  arquivo, largura_original, altura_original (como a foto é exibida, já com a orientação
  EXIF aplicada, antes de girar e recortar), girada (sim/não) e, para cada modelo
  (prefixos principal_ e d9c_): classe_prevista, prob_prevista, top1..top3 e
  prob_top1..prob_top3, com os nomes de src/classe.py.

O script não imprime nenhuma previsão nem resumo por classe (a rotulagem com o
especialista é feita às cegas).

Uso:
    python scripts/d7_campo.py --pasta data/campo/todas --saida results/campo/previsoes_campo.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from d9c_avaliar import carregar_modelos  # noqa: E402
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

MODELOS = {
    "principal": "20260922-2107_mobilenet_v2_finetune_final",
    "d9c": "20260923-1725_mobilenet_v2_finetune_d9c",
}
EXTENSOES = {".jpg", ".jpeg", ".png"}
TOP = 3


def preparar(caminho: Path) -> tuple[Image.Image, int, int, bool]:
    """Passos 1 a 3 da regra fixa, menos o transform. Devolve a imagem já deitada e
    recortada em 3:2, a largura e a altura originais e se ela foi girada."""
    with Image.open(caminho) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    largura, altura = img.size
    girada = altura > largura
    if girada:
        img = img.transpose(Image.Transpose.ROTATE_90)  # 90° anti-horário
    return recortar_3x2(img), largura, altura, girada


class FotosCampo(Dataset):
    def __init__(self, caminhos: list[Path]):
        self.caminhos = caminhos
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        img, largura, altura, girada = preparar(self.caminhos[i])
        return self.transform(img), i, largura, altura, girada


def listar(pasta: Path) -> list[Path]:
    arquivos = sorted(f for f in pasta.iterdir() if f.is_file())
    fotos = [f for f in arquivos if f.suffix.lower() in EXTENSOES]
    ignorados = [f.name for f in arquivos if f.suffix.lower() not in EXTENSOES]
    if ignorados:
        print(f"Ignorados ({len(ignorados)}, extensão fora de {sorted(EXTENSOES)}): {ignorados}")
    return fotos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", type=Path, default=DATA_DIR / "campo" / "todas")
    ap.add_argument("--saida", type=Path, default=RESULTS_DIR / "campo" / "previsoes_campo.csv")
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    if not args.pasta.is_dir():
        sys.exit(f"Pasta não encontrada: {args.pasta}")
    caminhos = listar(args.pasta)
    if not caminhos:
        sys.exit(f"Nenhuma foto .jpg/.jpeg/.png em {args.pasta}")
    print(f"Fotos: {len(caminhos)} em {args.pasta}")

    conjuntos = {rotulo: carregar_modelos(exp)[0] for rotulo, exp in MODELOS.items()}

    n = len(caminhos)
    probs = {rotulo: np.zeros((n, N_CLASSES), dtype=np.float32) for rotulo in MODELOS}
    larguras, alturas = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    giradas = np.zeros(n, dtype=bool)
    dl = DataLoader(FotosCampo(caminhos), batch_size=args.lote)
    with torch.no_grad():
        for x, idx, larg, alt, gir in tqdm(dl, desc="Classificando"):
            i = idx.numpy()
            larguras[i], alturas[i], giradas[i] = larg.numpy(), alt.numpy(), gir.numpy()
            for rotulo, modelos in conjuntos.items():
                # mesma média do Nível 2 (d9c_avaliar.py e d9c_nivel2_definitivo.py)
                p = torch.stack([torch.softmax(m(x), dim=1) for m in modelos]).mean(0)
                probs[rotulo][i] = p.numpy()

    df = pd.DataFrame({
        "arquivo": [c.name for c in caminhos],
        "largura_original": larguras,
        "altura_original": alturas,
        "girada": np.where(giradas, "sim", "não"),
    })
    for rotulo, p in probs.items():
        ordem = np.argsort(-p, axis=1, kind="stable")[:, :TOP]  # 1ª coluna = argmax
        nomes = np.vectorize(lambda c: CLASSES_CURTO[str(c + 1)])(ordem)
        top_p = np.take_along_axis(p, ordem, axis=1).round(4)
        df[f"{rotulo}_classe_prevista"] = nomes[:, 0]
        df[f"{rotulo}_prob_prevista"] = top_p[:, 0]
        for k in range(TOP):
            df[f"{rotulo}_top{k + 1}"] = nomes[:, k]
            df[f"{rotulo}_prob_top{k + 1}"] = top_p[:, k]

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False)
    print(f"\n{n} fotos classificadas ({int(giradas.sum())} giradas) pelos modelos: "
          f"{', '.join(MODELOS)}")
    print(f"Arquivo salvo: {args.saida}")


if __name__ == "__main__":
    main()
