"""Checagem do pipeline da D6 (descartar erro de código antes de interpretar o Nível 2).

Para cada fold, carrega o modelo salvo e classifica as imagens de TESTE daquele fold
do TLA usando exatamente o mesmo caminho da D6 (leitura com draft, recorte 3:2,
transformação de validação). A acurácia deve bater com a registrada no treino
(metricas_folds.csv). Se bater, o carregamento dos modelos e o pré-processamento
estão corretos, e a queda no Nível 2 é real.

Uso:
    python scripts/d6_checagem.py --experimento 20260922-2107_mobilenet_v2_finetune_final
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR, TLA_RAW_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


class CaminhoD6(Dataset):
    def __init__(self, arquivos, rotulos):
        self.arquivos, self.rotulos = arquivos, rotulos
        self.t = transformacoes(treino=False)

    def __len__(self):
        return len(self.arquivos)

    def __getitem__(self, i):
        with Image.open(TLA_RAW_DIR / self.arquivos[i]) as im:
            im.draft("RGB", (672, 448))
            img = recortar_3x2(im.convert("RGB"))
        return self.t(img), self.rotulos[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True)
    args = ap.parse_args()
    pasta = RESULTS_DIR / "experimentos" / args.experimento
    cfg = json.loads((pasta / "config.json").read_text())
    registrado = pd.read_csv(pasta / "metricas_folds.csv").set_index("fold")["acuracia"]
    splits = RESULTS_DIR / "splits" / cfg.get("modo_split", "kfold")

    print(f"{'fold':>4} | {'acurácia registrada':>20} | {'acurácia pelo caminho da D6':>28}")
    for fold in registrado.index:
        df = pd.read_csv(splits / f"fold_{fold}.csv", dtype={"classe": str})
        df = df[df["conjunto"] == "teste"]
        ds = CaminhoD6(df["arquivo"].tolist(), (df["classe"].astype(int) - 1).tolist())
        m, _ = criar_modelo(cfg["arquitetura"], N_CLASSES)
        m.load_state_dict(torch.load(pasta / f"modelo_fold{fold}.pt", map_location="cpu"))
        m.eval()
        acertos = 0
        with torch.no_grad():
            for x, y in DataLoader(ds, batch_size=16):
                acertos += (m(x).argmax(1) == y).sum().item()
        print(f"{fold:>4} | {registrado[fold]:>20.3f} | {acertos / len(ds):>28.3f}")


if __name__ == "__main__":
    main()
