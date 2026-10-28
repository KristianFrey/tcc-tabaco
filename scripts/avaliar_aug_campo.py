"""Compara o modelo complementar com a versão treinada com aumento de dados "estilo campo" e
suavização de rótulos (experimento complementar_aug_campo), nos três níveis.

As duas previsões usam a média dos 5 modelos das partições, também sobre as versões espelhadas
da imagem. Critérios fixados antes de treinar a versão nova:

  1. Nível 1 (teste do TLA, cada partição com o seu modelo): acurácia >= a do complementar;
  2. Nível 2 (metade de teste do conjunto externo): acurácia >= a do complementar;
  3. Campo, com limiar de confiança 0,7: mais folhas doentes certas que o complementar (sem
     contar "queima bacteriana" na pasta "mancha", um atalho visto no complementar) e menos
     folhas doentes ditas "Saudável".

Referência do campo: a classificação provisória do autor por grupos de sintoma, nas subpastas
de data/classificacao_fotos_campo/, até chegar a classificação do especialista. Acerto = classe
prevista dentro do grupo aceito (GRUPOS). As pastas que não estão em GRUPOS ficam fora da conta.

Saída:
  results/tabelas/aug_campo_comparacao.csv e .md
  results/campo/aug_campo_previsoes_grupos.csv

Uso:
    python scripts/avaliar_aug_campo.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.dataset import TLADataset  # noqa: E402
from src.externo import FonteUnificadaDataset  # noqa: E402
from src.previsao import carregar_modelos, media_softmax_espelhada, preparar_foto_campo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

COMPLEMENTAR = "20260923-1725_mobilenet_v2_finetune_complementar"
AUG_CAMPO = "20261015-2307_mobilenet_v2_finetune_complementar_aug_campo"
LIMIAR = 0.7
# pasta do autor -> classes do TLA aceitas como acerto ("talo preto" aceita canela-preta e
# faixa-das-nervuras, porque a necrose nas nervuras pode ser de qualquer uma das duas)
GRUPOS = {"saudavel": {16}, "virose": {7, 8, 9, 10}, "talo preto": {6, 9},
          "mancha": {1, 2, 3, 4, 5}, "mancha circular": {2, 3, 5},
          "pontinhos brancos": {3, 11}, "escaldura": {12}, "mutação deformação": {13}}
TF = transformacoes(treino=False)


def rodar(modelos: list, ds) -> tuple[np.ndarray, np.ndarray]:
    """Classe real (1..16) e probabilidades de cada imagem de um dataset."""
    ys, ps = [], []
    for x, y in DataLoader(ds, batch_size=32):
        ys += y.tolist()
        ps.append(media_softmax_espelhada(modelos, x))
    return np.array(ys) + 1, torch.cat(ps).numpy()


def nivel1(modelos: list) -> tuple[np.ndarray, np.ndarray]:
    """Teste do TLA: cada partição é classificada pelo modelo treinado sem ela."""
    partes = [rodar([modelos[f]], TLADataset(RESULTS_DIR / "splits" / "kfold" / f"fold_{f}.csv", "teste", TF))
              for f in range(5)]
    return np.concatenate([p[0] for p in partes]), np.concatenate([p[1] for p in partes])


def nivel2(modelos: list) -> tuple[np.ndarray, np.ndarray]:
    return rodar(modelos, FonteUnificadaDataset(RESULTS_DIR / "splits" / "externo_unificado.csv", "teste", TF))


def fotos_campo() -> tuple[pd.DataFrame, torch.Tensor]:
    """As fotos de campo que estão nas pastas de GRUPOS, já preparadas para o modelo."""
    raiz = DATA_DIR / "classificacao_fotos_campo"
    campo = pd.DataFrame([{"arquivo": f.name, "pasta": p.name} for p in sorted(raiz.iterdir())
                          if p.is_dir() and p.name in GRUPOS for f in sorted(p.iterdir())])
    xc = torch.stack([TF(preparar_foto_campo(DATA_DIR / "campo" / "todas" / a)[0]) for a in campo["arquivo"]])
    return campo, xc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug-campo", default=AUG_CAMPO, help="experimento treinado com --aug-campo")
    args = ap.parse_args()
    exps = {"complementar": COMPLEMENTAR, "complementar_aug_campo": args.aug_campo}

    campo, xc = fotos_campo()
    aceitas = [GRUPOS[p] for p in campo["pasta"]]
    doente = (campo["pasta"] != "saudavel").to_numpy()
    print(f"Campo: {len(campo)} fotos na conta")

    linhas = []
    for nome, exp in exps.items():
        modelos = carregar_modelos(exp)
        y1, p1 = nivel1(modelos)
        y2, p2 = nivel2(modelos)
        p3 = media_softmax_espelhada(modelos, xc).numpy()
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
    base, nova = tab.iloc[0], tab.iloc[1]
    criterios = {
        "Nível 1 >= complementar": nova["n1_acuracia"] >= base["n1_acuracia"],
        "Nível 2 >= complementar": nova["n2_acuracia"] >= base["n2_acuracia"],
        "Campo: mais doentes certas (sem atalho)":
            nova["campo_doentes_certas_sem_atalho"] > base["campo_doentes_certas_sem_atalho"],
        "Campo: menos doentes ditas saudáveis":
            nova["campo_doente_dito_saudavel"] < base["campo_doente_dito_saudavel"],
    }

    tabelas = RESULTS_DIR / "tabelas"
    tabelas.mkdir(exist_ok=True)
    tab.to_csv(tabelas / "aug_campo_comparacao.csv", index=False)
    md = [f"| medida | {' | '.join(exps)} |", "|---|---|---|"]
    md += [f"| {c} | {base[c]} | {nova[c]} |" for c in tab.columns if c not in ("modelo", "experimento")]
    md += ["", "| critério (fixado antes do treino) | atendido |", "|---|---|"]
    md += [f"| {k} | {'sim' if v else 'não'} |" for k, v in criterios.items()]
    (tabelas / "aug_campo_comparacao.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    campo.to_csv(RESULTS_DIR / "campo" / "aug_campo_previsoes_grupos.csv", index=False, encoding="utf-8-sig")

    print("\n" + "\n".join(md))
    print("\nRespostas confiantes (>= 0,7) em folhas doentes, por pasta:")
    for nome in exps:
        sub = campo[(campo[f"{nome}_confianca"] >= LIMIAR) & doente]
        print(f"  {nome}:")
        for p, g in sub.groupby("pasta"):
            print(f"    {p:20s} {g[f'{nome}_prevista'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
