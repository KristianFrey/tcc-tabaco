"""Experimento complementar: compara o modelo final e o modelo complementar na metade
"teste" do conjunto externo.

O modelo complementar treinou com o TLA mais a metade "treino" das fotos externas
(results/splits/externo_unificado.csv). A metade "teste" (230 fotos) não entrou no treino de
nenhum dos dois, e nenhuma foto aparece nas duas metades (scripts/externo_unificar.py).

Mede a acurácia, quantas viroses foram classificadas como alguma virose, quantas folhas
doentes como alguma doença e quantas saudáveis como saudáveis, e põe lado a lado o F1 por
classe dos dois modelos na base TLA.

Saída em results/externo/final_vs_complementar/:
  previsoes_teste.csv, por_classe_final.csv, por_classe_complementar.csv,
  resumo_comparacao.csv, nivel1_f1_por_classe.csv

Uso:
    python scripts/externo_comparar_complementar.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR  # noqa: E402
from src.externo import ImagensExternas  # noqa: E402
from src.metricas import N_CLASSES, metricas_por_classe  # noqa: E402
from src.previsao import carregar_modelos, media_softmax  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

FINAL = "20260922-2107_mobilenet_v2_finetune_final"
COMPLEMENTAR = "20260923-1725_mobilenet_v2_finetune_complementar"
VIRUS = {7, 8, 9, 10}  # mosaico-do-fumo, mosaico-do-pepino, faixa-das-nervuras, vira-cabeça
SAUDAVEL = 16


def classificar(experimento: str, df: pd.DataFrame, lote: int) -> np.ndarray:
    modelos = carregar_modelos(experimento)
    dl = DataLoader(ImagensExternas(df, transformacoes(treino=False)), batch_size=lote)
    probs = np.zeros((len(df), N_CLASSES), dtype=np.float32)
    for x, idx in tqdm(dl, desc="Classificando"):
        probs[idx.numpy()] = media_softmax(modelos, x).numpy()
    return probs


def taxa(serie: pd.Series) -> float:
    return serie.mean() if len(serie) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=FINAL, help="experimento do modelo final (só TLA)")
    ap.add_argument("--complementar", default=COMPLEMENTAR, help="experimento do modelo complementar")
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    df = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")
    teste = df[df["conjunto"] == "teste"].reset_index(drop=True)
    print(f"Metade de teste do conjunto externo: {len(teste)} imagens\n")

    saida = RESULTS_DIR / "externo" / "final_vs_complementar"
    saida.mkdir(parents=True, exist_ok=True)

    modelos = [("final", args.final), ("complementar", args.complementar)]
    for rotulo, experimento in modelos:
        probs = classificar(experimento, teste, args.lote)
        teste[f"prevista_{rotulo}"] = probs.argmax(1) + 1
        teste[f"confianca_{rotulo}"] = probs.max(1)
    teste.to_csv(saida / "previsoes_teste.csv", index=False)

    linhas = []
    for rotulo, experimento in modelos:
        col = f"prevista_{rotulo}"
        doentes = teste[teste["classe"] != SAUDAVEL]
        viroses = teste[teste["classe"].isin(VIRUS)]
        saudavel = teste[teste["classe"] == SAUDAVEL]
        linhas.append({
            "modelo": rotulo, "experimento": experimento,
            "acuracia": round(float((teste["classe"] == teste[col]).mean()), 4),
            "viroses_como_virose": round(float(taxa(viroses[col].isin(VIRUS))), 4), "n_viroses": len(viroses),
            "doentes_como_doentes": round(float(taxa(doentes[col] != SAUDAVEL)), 4), "n_doentes": len(doentes),
            "recall_saudavel": round(float(taxa(saudavel[col] == SAUDAVEL)), 4), "n_saudavel": len(saudavel),
        })
        metricas_por_classe(teste, col).to_csv(saida / f"por_classe_{rotulo}.csv", index=False)

    resumo = pd.DataFrame(linhas)
    resumo.to_csv(saida / "resumo_comparacao.csv", index=False)
    print("\n=== Metade de teste do conjunto externo ===")
    print(resumo.to_string(index=False))

    f1_final = pd.read_csv(RESULTS_DIR / "experimentos" / args.final / "por_classe.csv")[["classe", "nome", "f1"]]
    f1_comp = pd.read_csv(RESULTS_DIR / "experimentos" / args.complementar / "por_classe.csv")[["classe", "f1"]]
    n1 = f1_final.merge(f1_comp, on="classe", suffixes=("_final", "_complementar"))
    n1["diferenca"] = n1["f1_complementar"] - n1["f1_final"]
    n1.to_csv(saida / "nivel1_f1_por_classe.csv", index=False)
    print("\n=== Base TLA: F1 por classe ===")
    print(n1.round(3).to_string(index=False))
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
