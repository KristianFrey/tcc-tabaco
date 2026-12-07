"""Métricas de classificação (média macro, adequada a classes desbalanceadas)."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

from src.classe import CLASSES_CURTO

N_CLASSES = 16


def calcular(y_true, y_pred, n_classes: int = N_CLASSES) -> dict:
    """Acurácia, acurácia balanceada e precisão, recall e F1 em média macro."""
    ## Lista das 16 classes (0 a 15), para contar todas mesmo se alguma não aparecer
    rotulos = list(range(n_classes))
    ## Calcula precisão, recall e F1 de cada classe e tira a média simples das 16 (macro)
    ## zero_division=0: classe nunca prevista fica com precisão 0, em vez de dar erro
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=rotulos, average="macro", zero_division=0)
    return {
        ## Acertos dividido pelo total de imagens
        "acuracia": accuracy_score(y_true, y_pred),
        ## Média do recall de cada classe (mesmo valor do recall macro)
        "acuracia_balanceada": balanced_accuracy_score(y_true, y_pred),
        "precisao_macro": p,
        "recall_macro": r,
        "f1_macro": f,
    }


def por_classe(y_true, y_pred, nomes: dict, n_classes: int = N_CLASSES) -> pd.DataFrame:
    """Precisão, recall, F1 e suporte de cada classe, com o nome tirado de `nomes`."""
    rotulos = list(range(n_classes))
    ## Mesmo cálculo, mas sem média: um valor por classe, mais o suporte (nº de imagens da classe)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=rotulos, average=None, zero_division=0)
    ## Monta a tabela voltando para a numeração das pastas (1 a 16)
    return pd.DataFrame({
        "classe": [i + 1 for i in rotulos],
        "nome": [nomes.get(str(i + 1), str(i + 1)) for i in rotulos],
        "precisao": p, "recall": r, "f1": f, "suporte": s,
    })


def matriz(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    """Matriz de confusão (linhas = classe real, colunas = classe prevista)."""
    ## Conta quantas imagens de cada classe real foram previstas como cada classe
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def metricas_por_classe(df: pd.DataFrame, col_prevista: str) -> pd.DataFrame:
    """Recall e precisão das classes presentes em df["classe"], comparando com df[col_prevista]."""
    linhas = []
    ## Só as classes que aparecem no conjunto (usado no conjunto externo, que não tem as 16)
    for c in sorted(df["classe"].unique()):
        ## Imagens que são da classe e imagens que o modelo disse ser da classe
        reais = df[df["classe"] == c]
        previstas = df[df[col_prevista] == c]
        ## Acertos da classe
        tp = int((reais["classe"] == reais[col_prevista]).sum())
        ## Recall = acertos ÷ imagens da classe; precisão = acertos ÷ vezes que foi prevista
        linhas.append({"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais),
                       "recall": tp / len(reais),
                       "precisao": tp / len(previstas) if len(previstas) else float("nan")})
    return pd.DataFrame(linhas)
