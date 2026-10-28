"""Confere se os pesos salvos de um experimento reproduzem a acurácia de teste do treino.

Cada partição do TLA é classificada pelo seu modelo, mas lendo as imagens pelo mesmo caminho
da avaliação externa (JPEG lido já reduzido, recorte 3:2, transformação de avaliação). Se a
acurácia bater com a registrada no treino (metricas_folds.csv), o carregamento dos modelos e
o pré-processamento estão certos, e a queda no Nível 2 não vem de erro no código.

Uso:
    python scripts/checar_modelos_salvos.py --experimento 20260922-2107_mobilenet_v2_finetune_final
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR, TLA_RAW_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402
from src.previsao import carregar_modelos, media_softmax  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


class TesteComoExterno(Dataset):
    def __init__(self, arquivos, rotulos):
        self.arquivos, self.rotulos = arquivos, rotulos
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.arquivos)

    def __getitem__(self, i):
        with Image.open(TLA_RAW_DIR / self.arquivos[i]) as im:
            im.draft("RGB", (672, 448))
            img = recortar_3x2(im.convert("RGB"))
        return self.transform(img), self.rotulos[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", default="20260922-2107_mobilenet_v2_finetune_final")
    args = ap.parse_args()
    pasta = RESULTS_DIR / "experimentos" / args.experimento
    registrado = pd.read_csv(pasta / "metricas_folds.csv").set_index("fold")["acuracia"]
    modelos = carregar_modelos(args.experimento)

    print(f"{'partição':>8} | {'acurácia no treino':>18} | {'acurácia com os pesos salvos':>28}")
    for fold in registrado.index:
        df = pd.read_csv(RESULTS_DIR / "splits" / "kfold" / f"fold_{fold}.csv", dtype={"classe": str})
        df = df[df["conjunto"] == "teste"]
        ds = TesteComoExterno(df["arquivo"].tolist(), (df["classe"].astype(int) - 1).tolist())
        acertos = 0
        for x, y in DataLoader(ds, batch_size=16):
            acertos += (media_softmax([modelos[fold]], x).argmax(1) == y).sum().item()
        print(f"{fold:>8} | {registrado[fold]:>18.3f} | {acertos / len(ds):>28.3f}")


if __name__ == "__main__":
    main()
