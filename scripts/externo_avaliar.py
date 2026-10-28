"""Nível 2: avalia um modelo nas 460 fotos do conjunto externo (results/splits/externo_unificado.csv).

As fotos dos dois conjuntos do Roboflow foram reunidas e as repetidas removidas por
scripts/externo_unificar.py. Para o modelo final, que treinou só com o TLA, este é o resultado
do Nível 2. Não serve para o modelo complementar, que treinou com metade dessas fotos: para
ele, use scripts/externo_comparar_complementar.py.

Saída em results/externo/avaliacao/<experimento>/: previsoes.csv, por_classe.csv, resumo.json

Uso:
    python scripts/externo_avaliar.py --experimento 20260922-2107_mobilenet_v2_finetune_final
"""
import argparse
import json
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

VIRUS = {7, 8, 9, 10}  # mosaico-do-fumo, mosaico-do-pepino, faixa-das-nervuras, vira-cabeça
SAUDAVEL = 16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", default="20260922-2107_mobilenet_v2_finetune_final")
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    cfg = json.loads((RESULTS_DIR / "experimentos" / args.experimento / "config.json").read_text())
    if cfg.get("extra_treino"):
        print(f"*** AVISO: '{args.experimento}' treinou com metade destas fotos, então isto não é "
              "um teste independente. Use scripts/externo_comparar_complementar.py. ***")

    df = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")  # as 460, as duas metades
    print(f"Conjunto externo: {len(df)} imagens ({df['origem'].value_counts().to_dict()})")

    modelos = carregar_modelos(args.experimento)
    dl = DataLoader(ImagensExternas(df, transformacoes(treino=False)), batch_size=args.lote)
    probs = np.zeros((len(df), N_CLASSES), dtype=np.float32)
    for x, idx in tqdm(dl, desc="Classificando"):
        probs[idx.numpy()] = media_softmax(modelos, x).numpy()
    df["classe_prevista"] = probs.argmax(1) + 1
    df["confianca"] = probs.max(1)

    saida = RESULTS_DIR / "externo" / "avaliacao" / args.experimento
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "previsoes.csv", index=False)
    pc = metricas_por_classe(df, "classe_prevista")
    pc.to_csv(saida / "por_classe.csv", index=False)

    doentes = df[df["classe"] != SAUDAVEL]
    viroses = df[df["classe"].isin(VIRUS)]
    saudavel = df[df["classe"] == SAUDAVEL]
    resumo = {
        "experimento": args.experimento, "fonte": "externo_unificado (v4hx9+h7z8y deduplicado)",
        "n_imagens": len(df), "classes_presentes": int(df["classe"].nunique()),
        "acuracia": round(float((df["classe"] == df["classe_prevista"]).mean()), 4),
        "acuracia_balanceada": round(float(pc["recall"].mean()), 4),
        "viroses_como_virose": round(float(viroses["classe_prevista"].isin(VIRUS).mean()), 4),
        "n_viroses": len(viroses),
        "doentes_como_doentes": round(float((doentes["classe_prevista"] != SAUDAVEL).mean()), 4),
        "n_doentes": len(doentes),
        "recall_saudavel": (round(float((saudavel["classe_prevista"] == SAUDAVEL).mean()), 4)
                            if len(saudavel) else None),
        "n_saudavel": len(saudavel),
    }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    print(f"\n=== Nível 2: {args.experimento} ===")
    print(f"Acurácia: {resumo['acuracia']:.3f} | balanceada: {resumo['acuracia_balanceada']:.3f}")
    print(pc.round(3).to_string(index=False))
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
