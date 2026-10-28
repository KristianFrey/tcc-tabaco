"""D10 — avaliação: compara o D9c e o D10 (ambos com TTA, média dos 5 modelos das partições)
nos três níveis, pelos critérios fixados ANTES de treinar o D10:

  1. Nível 1 (teste do TLA, cada partição com o seu modelo): D10 >= D9c;
  2. Nível 2 (metade de teste da fonte externa unificada): D10 >= D9c;
  3. Campo, limiar de confiança 0,7: mais folhas doentes certas que o D9c (contando à parte
     "queima bacteriana" na pasta "mancha", o atalho visto no D9c) e menos folhas doentes
     ditas "Saudável".

Referência do campo: a classificação do autor por grupos de sintoma, nas subpastas de
data/classificacao_fotos_campo/ (provisória até o gabarito do especialista). Acerto = classe
prevista dentro do grupo aceito (GRUPOS). Fotos em "mofo azul", "amarelao chuva", "não sei ao
certo" e "não é foto boa" ficam fora da conta. Pré-processamento das fotos de campo igual ao
do scripts/d7_campo.py.

Saída:
  results/tabelas/d10_comparacao.csv e .md
  results/campo/d10_previsoes_grupos.csv

Uso:
    python scripts/d10_avaliar.py --d10 <id do experimento D10>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.dataset import TLADataset  # noqa: E402
from src.externo import FonteUnificadaDataset, recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

D9C = "20260923-1725_mobilenet_v2_finetune_d9c"
LIMIAR = 0.7
# pasta do autor -> classes do TLA aceitas como acerto ("talo preto" aceita canela-preta e
# faixa-das-nervuras, porque a necrose nas nervuras pode ser de qualquer uma das duas)
GRUPOS = {"saudavel": {16}, "virose": {7, 8, 9, 10}, "talo preto": {6, 9},
          "mancha": {1, 2, 3, 4, 5}, "mancha circular": {2, 3, 5},
          "pontinhos brancos": {3, 11}, "escaldura": {12}, "mutação deformação": {13}}
TF = transformacoes(treino=False)


def carregar_modelos(exp: str) -> list:
    modelos = []
    for f in range(5):
        m, _ = criar_modelo("mobilenet_v2", N_CLASSES)
        m.load_state_dict(torch.load(RESULTS_DIR / "experimentos" / exp / f"modelo_fold{f}.pt", map_location="cpu"))
        modelos.append(m.eval())
    return modelos


def tta(modelos: list, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return torch.stack([torch.softmax(m(v), 1) for m in modelos
                            for v in (x, x.flip(3), x.flip(2), x.flip(2).flip(3))]).mean(0)


def rodar(modelos: list, ds) -> tuple[np.ndarray, np.ndarray]:
    ys, ps = [], []
    for x, y in DataLoader(ds, batch_size=32):
        ys += y.tolist()
        ps.append(tta(modelos, x))
    return np.array(ys) + 1, torch.cat(ps).numpy()


def preparar(caminho: Path) -> Image.Image:  # regra do scripts/d7_campo.py
    with Image.open(caminho) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    if img.height > img.width:
        img = img.transpose(Image.Transpose.ROTATE_90)
    return recortar_3x2(img)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d10", required=True, help="id do experimento D10 em results/experimentos")
    args = ap.parse_args()
    exps = {"D9c": D9C, "D10": args.d10}

    raiz = DATA_DIR / "classificacao_fotos_campo"
    campo = pd.DataFrame([{"arquivo": f.name, "pasta": p.name} for p in sorted(raiz.iterdir())
                          if p.is_dir() and p.name in GRUPOS for f in sorted(p.iterdir())])
    xc = torch.stack([TF(preparar(DATA_DIR / "campo" / "todas" / a)) for a in campo["arquivo"]])
    aceitas = [GRUPOS[p] for p in campo["pasta"]]
    doente = (campo["pasta"] != "saudavel").to_numpy()
    ds2 = FonteUnificadaDataset(RESULTS_DIR / "splits" / "externo_unificado.csv", "teste", TF)
    print(f"Campo: {len(campo)} fotos na conta | Nível 2: {len(ds2)} imagens")

    linhas = []
    for nome, exp in exps.items():
        modelos = carregar_modelos(exp)
        n1 = [rodar([modelos[f]], TLADataset(RESULTS_DIR / "splits" / "kfold" / f"fold_{f}.csv", "teste", TF))
              for f in range(5)]
        y1, p1 = np.concatenate([a[0] for a in n1]), np.concatenate([a[1] for a in n1])
        y2, p2 = rodar(modelos, ds2)
        p3 = tta(modelos, xc).numpy()
        pred, conf = p3.argmax(1) + 1, p3.max(1)
        ok = np.array([a in s for a, s in zip(pred, aceitas)])
        resp = conf >= LIMIAR
        atalho = resp & ok & (campo["pasta"] == "mancha").to_numpy() & (pred == 1)
        linhas.append({
            "modelo": nome, "experimento": exp,
            "n1_acuracia": round(float((p1.argmax(1) + 1 == y1).mean()), 4),
            "n2_acuracia": round(float((p2.argmax(1) + 1 == y2).mean()), 4),
            "campo_acerto_grupo": round(float(ok.mean()), 4),
            "campo_responde": round(float(resp.mean()), 4),
            "campo_acerto_respondidas": round(float(ok[resp].mean()), 4) if resp.any() else None,
            "campo_doentes_certas_respondidas": int((resp & ok & doente).sum()),
            "campo_doentes_certas_sem_atalho": int((resp & ok & doente & ~atalho).sum()),
            "campo_doente_dito_saudavel": int((resp & doente & (pred == 16)).sum()),
        })
        campo[f"{nome}_prevista"] = [CLASSES_CURTO[str(i)] for i in pred]
        campo[f"{nome}_confianca"] = conf.round(4)
        campo[f"{nome}_acerto_grupo"] = ok
        print(f"{nome} avaliado", flush=True)

    tab = pd.DataFrame(linhas)
    d9c, d10 = tab.iloc[0], tab.iloc[1]
    criterios = {
        "Nível 1 >= D9c": d10["n1_acuracia"] >= d9c["n1_acuracia"],
        "Nível 2 >= D9c": d10["n2_acuracia"] >= d9c["n2_acuracia"],
        "Campo: mais doentes certas (sem atalho)":
            d10["campo_doentes_certas_sem_atalho"] > d9c["campo_doentes_certas_sem_atalho"],
        "Campo: menos doentes ditas saudáveis":
            d10["campo_doente_dito_saudavel"] < d9c["campo_doente_dito_saudavel"],
    }

    (RESULTS_DIR / "tabelas").mkdir(exist_ok=True)
    tab.to_csv(RESULTS_DIR / "tabelas" / "d10_comparacao.csv", index=False)
    md = ["| medida | D9c | D10 |", "|---|---|---|"]
    md += [f"| {c} | {d9c[c]} | {d10[c]} |" for c in tab.columns if c not in ("modelo", "experimento")]
    md += ["", "| critério (fixado antes do treino) | atendido |", "|---|---|"]
    md += [f"| {k} | {'sim' if v else 'não'} |" for k, v in criterios.items()]
    (RESULTS_DIR / "tabelas" / "d10_comparacao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    campo.to_csv(RESULTS_DIR / "campo" / "d10_previsoes_grupos.csv", index=False, encoding="utf-8-sig")

    print("\n" + "\n".join(md))
    print("\nRespostas confiantes (>= 0,7) em folhas doentes, por pasta:")
    for nome in exps:
        sub = campo[(campo[f"{nome}_confianca"] >= LIMIAR) & doente]
        print(f"  {nome}:")
        for p, g in sub.groupby("pasta"):
            print(f"    {p:20s} {g[f'{nome}_prevista'].value_counts().to_dict()}")
    print(f"\nTabelas em {RESULTS_DIR / 'tabelas'} | previsões em {RESULTS_DIR / 'campo' / 'd10_previsoes_grupos.csv'}")


if __name__ == "__main__":
    main()
