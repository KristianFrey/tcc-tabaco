"""D9c — avaliação: compara o modelo atual e o D9c na mesma metade de teste da fonte
externa unificada (results/splits/externo_unificado.csv, conjunto == "teste"), que o D9c
nunca viu no treino (garantido por construção no scripts/d9c_unificar.py — nenhuma chave
aparece nos dois lados).

Reporta: acurácia, viroses como virose (grupo {TMV, CMV, PVY, TSWV}), doentes como
doentes, recall da classe Saudável, e o F1 por classe no Nível 1 (teste do TLA) dos dois
modelos lado a lado.

Sem ajuste de hiperparâmetro ou escolha de modelo olhando esse teste: os dois modelos já
estavam treinados antes desta avaliação rodar.

Saída em results/nivel2/externo_unificado/:
  previsoes_teste.csv, por_classe_atual.csv, por_classe_d9c.csv,
  resumo_comparacao.csv, nivel1_f1_por_classe.csv

Uso:
    python scripts/d9c_avaliar.py --atual 20260922-2107_mobilenet_v2_finetune_final --d9c 20260923-1725_mobilenet_v2_finetune_d9c
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

RAIZES = {"v4hx9": DATA_DIR / "externo" / "v4hx9", "h7z8y": DATA_DIR / "externo" / "h7z8y"}
VIRUS = {7, 8, 9, 10}  # TMV, CMV, PVY, TSWV


class ListaTeste(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        linha = self.df.iloc[i]
        with Image.open(RAIZES[linha["origem"]] / linha["arquivo"]) as im:
            im.draft("RGB", (672, 448))
            img = recortar_3x2(im.convert("RGB"))
        return self.transform(img), i


def carregar_modelos(exp_id: str) -> tuple[list, dict]:
    pasta_exp = RESULTS_DIR / "experimentos" / exp_id
    cfg = json.loads((pasta_exp / "config.json").read_text())
    pesos = sorted(pasta_exp.glob("modelo_fold*.pt"))
    if not pesos:
        sys.exit(f"Nenhum modelo_fold*.pt em {pasta_exp}. O experimento foi rodado com --salvar-modelo?")
    modelos = []
    for p in pesos:
        m, _ = criar_modelo(cfg["arquitetura"], N_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        modelos.append(m)
    print(f"{exp_id}: arquitetura {cfg['arquitetura']} | {len(modelos)} modelos | "
          f"extra_treino={cfg.get('extra_treino')}")
    return modelos, cfg


def classificar(exp_id: str, df: pd.DataFrame, lote: int) -> np.ndarray:
    modelos, _ = carregar_modelos(exp_id)
    dl = DataLoader(ListaTeste(df), batch_size=lote)
    probs = np.zeros((len(df), N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc=f"Classificando ({exp_id})"):
            p = torch.stack([torch.softmax(m(x), dim=1) for m in modelos]).mean(0)
            probs[idx.numpy()] = p.numpy()
    return probs


def metricas_por_classe(df: pd.DataFrame, col_prevista: str) -> pd.DataFrame:
    linhas = []
    for c in sorted(df["classe"].unique()):
        reais = df[df["classe"] == c]
        previstas = df[df[col_prevista] == c]
        tp = int((reais["classe"] == reais[col_prevista]).sum())
        linhas.append({"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais),
                       "recall": tp / len(reais),
                       "precisao": tp / len(previstas) if len(previstas) else float("nan")})
    return pd.DataFrame(linhas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atual", required=True, help="id do experimento do modelo atual (só TLA)")
    ap.add_argument("--d9c", required=True, help="id do experimento do modelo D9c")
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    csv_split = RESULTS_DIR / "splits" / "externo_unificado.csv"
    df = pd.read_csv(csv_split)
    teste = df[df["conjunto"] == "teste"].reset_index(drop=True)
    print(f"Teste (fonte unificada, nunca visto pelo D9c no treino): {len(teste)} imagens\n")

    saida = RESULTS_DIR / "nivel2" / "externo_unificado"
    saida.mkdir(parents=True, exist_ok=True)

    modelos_avaliar = [("atual", args.atual), ("d9c", args.d9c)]
    for rotulo, exp_id in modelos_avaliar:
        probs = classificar(exp_id, teste, args.lote)
        teste[f"prevista_{rotulo}"] = probs.argmax(1) + 1
        teste[f"confianca_{rotulo}"] = probs.max(1)
    teste.to_csv(saida / "previsoes_teste.csv", index=False)

    linhas_resumo = []
    for rotulo, exp_id in modelos_avaliar:
        col = f"prevista_{rotulo}"
        acc = (teste["classe"] == teste[col]).mean()
        doentes = teste[teste["classe"] != 16]
        doentes_como_doentes = (doentes[col] != 16).mean() if len(doentes) else float("nan")
        viroses = teste[teste["classe"].isin(VIRUS)]
        viroses_como_virose = viroses[col].isin(VIRUS).mean() if len(viroses) else float("nan")
        saudavel = teste[teste["classe"] == 16]
        recall_saudavel = (saudavel[col] == 16).mean() if len(saudavel) else float("nan")
        linhas_resumo.append({
            "modelo": rotulo, "experimento": exp_id, "acuracia": round(float(acc), 4),
            "viroses_como_virose": round(float(viroses_como_virose), 4), "n_viroses": len(viroses),
            "doentes_como_doentes": round(float(doentes_como_doentes), 4), "n_doentes": len(doentes),
            "recall_saudavel": round(float(recall_saudavel), 4), "n_saudavel": len(saudavel),
        })
        metricas_por_classe(teste, col).to_csv(saida / f"por_classe_{rotulo}.csv", index=False)

    resumo = pd.DataFrame(linhas_resumo)
    resumo.to_csv(saida / "resumo_comparacao.csv", index=False)
    print("\n=== Resumo (fonte unificada, teste) ===")
    print(resumo.to_string(index=False))

    n1_atual = pd.read_csv(RESULTS_DIR / "experimentos" / args.atual / "por_classe.csv")[["classe", "nome", "f1"]]
    n1_d9c = pd.read_csv(RESULTS_DIR / "experimentos" / args.d9c / "por_classe.csv")[["classe", "f1"]]
    n1 = n1_atual.merge(n1_d9c, on="classe", suffixes=("_atual", "_d9c"))
    n1["diferenca"] = n1["f1_d9c"] - n1["f1_atual"]
    n1.to_csv(saida / "nivel1_f1_por_classe.csv", index=False)
    print("\n=== Nível 1 (TLA): F1 por classe ===")
    print(n1.round(3).to_string(index=False))

    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
