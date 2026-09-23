"""Métricas de classificação (média macro, adequada a classes desbalanceadas)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

N_CLASSES = 16


def calcular(y_true, y_pred, n_classes: int = N_CLASSES) -> dict:
    rotulos = list(range(n_classes))
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=rotulos, average="macro", zero_division=0)
    return {
        "acuracia": accuracy_score(y_true, y_pred),
        "acuracia_balanceada": balanced_accuracy_score(y_true, y_pred),
        "precisao_macro": p,
        "recall_macro": r,
        "f1_macro": f,
    }


def por_classe(y_true, y_pred, nomes: dict, n_classes: int = N_CLASSES) -> pd.DataFrame:
    rotulos = list(range(n_classes))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=rotulos, average=None, zero_division=0)
    return pd.DataFrame({
        "classe": [i + 1 for i in rotulos],
        "nome": [nomes.get(str(i + 1), str(i + 1)) for i in rotulos],
        "precisao": p, "recall": r, "f1": f, "suporte": s,
    })


def matriz(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
