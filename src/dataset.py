"""Dataset da base TLA, a partir das listas de cada partição (scripts/tla_dividir_particoes.py)."""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.config import TLA_RAW_DIR


class TLADataset(Dataset):
    """Lê uma partição (results/splits/kfold/fold_<n>.csv) e entrega um dos conjuntos.

    O rótulo é o número da pasta menos 1 (classes 0 a 15).
    """

    def __init__(self, csv_fold: Path, conjunto: str, transform, raiz: Path = TLA_RAW_DIR):
        df = pd.read_csv(csv_fold, dtype={"classe": str})
        self.df = df[df["conjunto"] == conjunto].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"Conjunto '{conjunto}' vazio em {csv_fold}")
        self.raiz = Path(raiz)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        linha = self.df.iloc[i]
        with Image.open(self.raiz / linha["arquivo"]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(linha["classe"]) - 1

    def rotulos(self) -> list[int]:
        return (self.df["classe"].astype(int) - 1).tolist()
