"""D11 — resposta em dois níveis (classe ou grupo de sintoma) com o D9c + TTA.

Compara a regra só com classe (limiar 0,7) com a regra classe -> grupo -> incerto
(src/resposta.py, mesmo limiar). Os grupos (src.classe.GRUPOS_SINTOMA) foram definidos pelo
aspecto do sintoma antes de olhar o campo. Ordem: Nível 1 e Nível 2 primeiro; o campo é
avaliado com a mesma regra, sem ajuste.

Acerto de uma resposta: a classe verdadeira está entre as classes que a resposta cobre (a
própria classe, ou todas as do grupo). No campo, a referência é o grupo de sintoma do autor
(scripts/d10_avaliar.GRUPOS): a resposta acerta se cobre alguma das classes aceitas.

Saída: results/tabelas/d11_resposta_grupo.csv e .md (acerto geral e separado por tipo de
resposta, porque a de grupo cobre mais classes e é mais fácil de acertar) e
results/campo/d11_doentes_ditas_saudaveis.csv (folhas doentes do campo respondidas como
"Saudável").

Uso:
    python scripts/d11_resposta_grupo.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from d10_avaliar import D9C, GRUPOS, TF, carregar_modelos, preparar, rodar, tta  # noqa: E402
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.dataset import TLADataset  # noqa: E402
from src.externo import FonteUnificadaDataset  # noqa: E402
from src.resposta import responder  # noqa: E402

LIMIAR = 0.7


def resumir(probs: np.ndarray, aceitas: list[set], doente: np.ndarray, usar_grupo: bool) -> dict:
    rs = [responder(p, LIMIAR, usar_grupo) for p in probs]
    resp = np.array([r["nivel"] != "incerto" for r in rs])
    ok = np.array([bool(r["classes_aceitas"] & a) for r, a in zip(rs, aceitas)])
    classe = np.array([r["nivel"] == "classe" for r in rs])
    grupo = np.array([r["nivel"] == "grupo" for r in rs])
    saud = np.array([r["resposta"] == "Saudável" for r in rs])
    taxa = lambda m: round(float(ok[m].mean()), 4) if m.any() else None  # noqa: E731
    return {"responde": round(float(resp.mean()), 4),
            "acerto_respondidas": taxa(resp),
            "erros_entregues": int((resp & ~ok).sum()),
            "respostas_classe": int(classe.sum()),
            "acerto_classe": taxa(classe),
            "respostas_grupo": int(grupo.sum()),
            "acerto_grupo": taxa(grupo),
            "doentes_com_resposta_certa": int((resp & ok & doente).sum()),
            "doente_dito_saudavel": int((resp & doente & saud).sum())}


def main() -> None:
    modelos = carregar_modelos(D9C)
    n1 = [rodar([modelos[f]], TLADataset(RESULTS_DIR / "splits" / "kfold" / f"fold_{f}.csv", "teste", TF))
          for f in range(5)]
    y1, p1 = np.concatenate([a[0] for a in n1]), np.concatenate([a[1] for a in n1])
    y2, p2 = rodar(modelos, FonteUnificadaDataset(RESULTS_DIR / "splits" / "externo_unificado.csv", "teste", TF))

    raiz = DATA_DIR / "classificacao_fotos_campo"
    campo = pd.DataFrame([{"arquivo": f.name, "pasta": p.name} for p in sorted(raiz.iterdir())
                          if p.is_dir() and p.name in GRUPOS for f in sorted(p.iterdir())])
    xc = torch.stack([TF(preparar(DATA_DIR / "campo" / "todas" / a)) for a in campo["arquivo"]])
    p3 = tta(modelos, xc).numpy()

    niveis = {"Nível 1 (TLA)": (p1, [{int(y)} for y in y1], y1 != 16),
              "Nível 2 (externo)": (p2, [{int(y)} for y in y2], y2 != 16),
              "Campo (grupos do autor)": (p3, [GRUPOS[p] for p in campo["pasta"]],
                                          (campo["pasta"] != "saudavel").to_numpy())}
    linhas = []
    for nivel, (p, aceitas, doente) in niveis.items():
        for regra, usar_grupo in (("só classe", False), ("classe ou grupo", True)):
            linhas.append({"nivel": nivel, "regra": regra, "imagens": len(p),
                           **resumir(p, aceitas, doente, usar_grupo)})
    tab = pd.DataFrame(linhas)
    (RESULTS_DIR / "tabelas").mkdir(exist_ok=True)
    tab.to_csv(RESULTS_DIR / "tabelas" / "d11_resposta_grupo.csv", index=False)
    cols = list(tab.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in linha) + " |" for linha in tab.itertuples(index=False)]
    (RESULTS_DIR / "tabelas" / "d11_resposta_grupo.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    print("\nCampo, regra classe ou grupo — respostas em folhas doentes, por pasta:")
    campo["resposta"] = [responder(p, LIMIAR)["resposta"] for p in p3]
    for pasta, g in campo[campo["pasta"] != "saudavel"].groupby("pasta"):
        print(f"  {pasta:20s} {g['resposta'].value_counts().to_dict()}")

    # Folhas doentes do campo respondidas como "Saudável" (confiança >= limiar)
    lista = []
    for i, linha in campo.iterrows():
        if linha["pasta"] != "saudavel" and linha["resposta"] == "Saudável":
            ordem = np.argsort(-p3[i])[:3] + 1
            lista.append({"arquivo": linha["arquivo"], "pasta": linha["pasta"],
                          "confianca_saudavel": round(float(p3[i][15]), 4),
                          **{f"top{k + 1}": CLASSES_CURTO[str(c)] for k, c in enumerate(ordem)},
                          **{f"prob_top{k + 1}": round(float(p3[i][c - 1]), 4) for k, c in enumerate(ordem)}})
    lista = pd.DataFrame(lista).sort_values("confianca_saudavel", ascending=False)
    lista.to_csv(RESULTS_DIR / "campo" / "d11_doentes_ditas_saudaveis.csv", index=False, encoding="utf-8-sig")
    print(f"\nFolhas doentes ditas Saudável: {len(lista)}")
    print(lista.to_string(index=False))


if __name__ == "__main__":
    main()
