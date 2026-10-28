"""D9c — Nível 2 definitivo: roda um modelo na fonte externa unificada inteira (as 460
imagens de results/splits/externo_unificado.csv, v4hx9+h7z8y deduplicadas por chave).

Para o modelo atual (20260922-2107_mobilenet_v2_finetune_final), que nunca treinou com
nenhuma dessas fotos, este é o número oficial do Nível 2 — substitui os resultados
separados de v4hx9 e h7z8y (que tinham sobreposição entre si não detectada na época).

Não use este script para avaliar o D9c: metade dessas 460 fotos entrou no treino dele.
Para o D9c, use scripts/d9c_avaliar.py (só a metade de teste).

Saída em results/nivel2/externo_unificado_completo/<experimento>/:
  previsoes.csv, por_classe.csv, resumo.json

Uso:
    python scripts/d9c_nivel2_definitivo.py --experimento 20260922-2107_mobilenet_v2_finetune_final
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


class ListaUnificada(Dataset):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True)
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    pasta_exp = RESULTS_DIR / "experimentos" / args.experimento
    cfg = json.loads((pasta_exp / "config.json").read_text())
    if cfg.get("extra_treino"):
        print(f"*** AVISO: '{args.experimento}' treinou com extra_treino="
              f"'{cfg['extra_treino']}'. Isso NÃO é um teste independente na fonte "
              f"unificada inteira — use scripts/d9c_avaliar.py (só a metade de teste). ***")

    df = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")  # todas as 460, treino+teste
    print(f"Fonte unificada inteira: {len(df)} imagens ({df['origem'].value_counts().to_dict()})")

    pesos = sorted(pasta_exp.glob("modelo_fold*.pt"))
    if not pesos:
        sys.exit(f"Nenhum modelo_fold*.pt em {pasta_exp}. O experimento foi rodado com --salvar-modelo?")
    modelos = []
    for p in pesos:
        m, _ = criar_modelo(cfg["arquitetura"], N_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        modelos.append(m)
    print(f"Arquitetura: {cfg['arquitetura']} | modelos carregados: {len(modelos)}")

    dl = DataLoader(ListaUnificada(df), batch_size=args.lote)
    probs = np.zeros((len(df), N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc="Classificando"):
            p = torch.stack([torch.softmax(m(x), dim=1) for m in modelos]).mean(0)
            probs[idx.numpy()] = p.numpy()
    df["classe_prevista"] = probs.argmax(1) + 1
    df["confianca"] = probs.max(1)

    saida = RESULTS_DIR / "nivel2" / "externo_unificado_completo" / args.experimento
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "previsoes.csv", index=False)

    linhas = []
    for c in sorted(df["classe"].unique()):
        reais = df[df["classe"] == c]
        previstas = df[df["classe_prevista"] == c]
        tp = int((reais["classe"] == reais["classe_prevista"]).sum())
        linhas.append({"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais),
                       "recall": tp / len(reais),
                       "precisao": tp / len(previstas) if len(previstas) else float("nan")})
    pc = pd.DataFrame(linhas)
    pc.to_csv(saida / "por_classe.csv", index=False)

    doentes = df[df["classe"] != 16]
    viroses = df[df["classe"].isin(VIRUS)]
    saudavel = df[df["classe"] == 16]
    resumo = {
        "experimento": args.experimento, "fonte": "externo_unificado (v4hx9+h7z8y deduplicado)",
        "n_imagens": len(df), "classes_presentes": int(df["classe"].nunique()),
        "acuracia": round(float((df["classe"] == df["classe_prevista"]).mean()), 4),
        "acuracia_balanceada": round(float(pc["recall"].mean()), 4),
        "viroses_como_virose": round(float(viroses["classe_prevista"].isin(VIRUS).mean()), 4),
        "n_viroses": len(viroses),
        "doentes_como_doentes": round(float((doentes["classe_prevista"] != 16).mean()), 4),
        "n_doentes": len(doentes),
        "recall_saudavel": round(float((saudavel["classe_prevista"] == 16).mean()), 4) if len(saudavel) else None,
        "n_saudavel": len(saudavel),
    }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    print(f"\n=== Nível 2 definitivo — {args.experimento} ===")
    print(f"Acurácia: {resumo['acuracia']:.3f} | balanceada: {resumo['acuracia_balanceada']:.3f}")
    print(pc.round(3).to_string(index=False))
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
