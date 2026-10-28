"""Teste de enquadramento no conjunto externo: a queda do Nível 2 vem do enquadramento?

As fotos do TLA mostram uma folha de perto; as externas, muitas vezes, a planta inteira. Aqui
cada uma das 460 fotos externas é dividida numa grade de blocos com a proporção 3:2 do TLA
(src.externo.gerar_blocos), cada bloco é classificado pelos 5 modelos do experimento, e as
respostas dos blocos de uma foto são combinadas por duas regras fixadas antes do teste:

  media:      média das probabilidades de todos os blocos da foto
  confiante:  resposta do bloco em que o modelo teve mais certeza (maior probabilidade)

O resultado "sem blocos" é lido das previsões de scripts/externo_avaliar.py para o mesmo
experimento. Não use com o modelo complementar: metade dessas fotos entrou no treino dele.

Saída em results/externo/enquadramento/<experimento>/: previsoes.csv, comparacao.csv, resumo.json

Uso:
    python scripts/externo_enquadramento.py --experimento 20260922-2107_mobilenet_v2_finetune_final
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
from src.config import RESULTS_DIR  # noqa: E402
from src.externo import RAIZES, gerar_blocos  # noqa: E402
from src.metricas import N_CLASSES, metricas_por_classe  # noqa: E402
from src.previsao import carregar_modelos, media_softmax  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

SAUDAVEL = 16


class BlocosExternos(Dataset):
    def __init__(self, df: pd.DataFrame, grade: int, sobreposicao: float):
        self.df = df.reset_index(drop=True)
        self.grade, self.sobreposicao = grade, sobreposicao
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        linha = self.df.iloc[i]
        with Image.open(RAIZES[linha["origem"]] / linha["arquivo"]) as im:
            im.draft("RGB", (672 * self.grade, 448 * self.grade))
            blocos = gerar_blocos(im.convert("RGB"), grade=self.grade, sobreposicao=self.sobreposicao)
        return torch.stack([self.transform(b) for b in blocos]), i


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", default="20260922-2107_mobilenet_v2_finetune_final")
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--grade", type=int, default=2, help="blocos por lado (grade x grade)")
    ap.add_argument("--sobreposicao", type=float, default=0.3, help="fração de sobreposição entre blocos vizinhos")
    args = ap.parse_args()

    cfg = json.loads((RESULTS_DIR / "experimentos" / args.experimento / "config.json").read_text())
    if cfg.get("extra_treino"):
        sys.exit(f"'{args.experimento}' treinou com metade destas fotos: o teste não seria independente.")
    csv_sem_blocos = RESULTS_DIR / "externo" / "avaliacao" / args.experimento / "previsoes.csv"
    if not csv_sem_blocos.exists():
        sys.exit(f"{csv_sem_blocos} não existe. Rode antes o scripts/externo_avaliar.py.")

    df = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")  # as 460, as duas metades
    sem = pd.read_csv(csv_sem_blocos)
    assert (sem["chave"].values == df["chave"].values).all(), "previsões sem blocos fora de ordem"
    df["classe_prevista_sem_blocos"] = sem["classe_prevista"]
    df["confianca_sem_blocos"] = sem["confianca"]

    n_blocos = args.grade ** 2
    print(f"=== Enquadramento: {len(df)} fotos x {n_blocos} blocos "
          f"(grade {args.grade}x{args.grade}, sobreposição {args.sobreposicao:.0%}) ===")

    modelos = carregar_modelos(args.experimento)
    dl = DataLoader(BlocosExternos(df, args.grade, args.sobreposicao), batch_size=args.lote)
    probs = np.zeros((len(df), n_blocos, N_CLASSES), dtype=np.float32)
    for x, idx in tqdm(dl, desc="Classificando"):
        b, k, c, h, w = x.shape
        probs[idx.numpy()] = media_softmax(modelos, x.view(b * k, c, h, w)).view(b, k, N_CLASSES).numpy()

    prob_media = probs.mean(axis=1)
    df["classe_prevista_media"] = prob_media.argmax(1) + 1
    df["confianca_media"] = prob_media.max(1)
    bloco_confiante = probs.max(axis=2).argmax(axis=1)
    prob_confiante = probs[np.arange(len(df)), bloco_confiante]
    df["classe_prevista_confiante"] = prob_confiante.argmax(1) + 1
    df["confianca_confiante"] = prob_confiante.max(1)

    saida = RESULTS_DIR / "externo" / "enquadramento" / args.experimento
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "previsoes.csv", index=False)

    regras = ["sem_blocos", "media", "confiante"]
    pcs = {r: metricas_por_classe(df, f"classe_prevista_{r}") for r in regras}
    comp = pcs["sem_blocos"][["classe", "nome", "n_imagens"]].copy()
    for r in regras:
        comp[f"recall_{r}"] = pcs[r]["recall"].values
    for r in regras:
        comp[f"precisao_{r}"] = pcs[r]["precisao"].values
    comp.to_csv(saida / "comparacao.csv", index=False)

    resumo = {"fonte": "externo_unificado (v4hx9+h7z8y deduplicado)", "experimento": args.experimento,
              "grade": args.grade, "sobreposicao": args.sobreposicao, "n_blocos_por_imagem": n_blocos,
              "n_imagens": len(df), "classes_presentes": len(comp)}
    for r in regras:
        col = f"classe_prevista_{r}"
        resumo[r] = {
            "acuracia": round(float((df["classe"] == df[col]).mean()), 4),
            "acuracia_balanceada": round(float(pcs[r]["recall"].mean()), 4),
            "doente_classificada_saudavel": int(((df["classe"] != SAUDAVEL) & (df[col] == SAUDAVEL)).sum()),
        }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    for r in regras:
        print(f"{r:11s} acurácia {resumo[r]['acuracia']:.3f} | "
              f"balanceada {resumo[r]['acuracia_balanceada']:.3f}")
    print("\nSensibilidade por classe (sem blocos → média → confiante):")
    print(comp.round(3).to_string(index=False))
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
