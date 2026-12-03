"""Avalia a regra de resposta em dois níveis (classe ou grupo da Tabela 1) com o modelo complementar.

Compara a regra só com classe (limiar 0,7) com a regra classe -> grupo -> incerto
(src/resposta.py, mesmo limiar). Os grupos são os da Tabela 1 do texto
(src.classe.GRUPOS_TABELA1), que em 11/11/2026 substituíram os grupos de sintoma
(src.classe.GRUPOS_SINTOMA) depois de ver os resultados de campo. Nível 1 e Nível 2 primeiro;
o campo é avaliado com a mesma regra, sem ajuste. As probabilidades incluem as versões
espelhadas da imagem.

Acerto: a classe verdadeira está entre as classes que a resposta cobre (a própria classe, ou
todas as do grupo). No campo, a referência é o grupo de sintoma do autor
(scripts/avaliar_aug_campo.GRUPOS): a resposta acerta se cobre alguma das classes aceitas.

Saída: results/tabelas/resposta_grupo.csv e .md (acerto geral e separado por tipo de resposta,
porque a de grupo cobre mais classes e é mais fácil de acertar) e
results/campo/resposta_grupo_doentes_ditas_saudaveis.csv (folhas doentes do campo respondidas
como "Saudável").

Uso:
    python scripts/avaliar_resposta_grupo.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from avaliar_aug_campo import COMPLEMENTAR, GRUPOS, fotos_campo, nivel1, nivel2  # noqa: E402
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.previsao import carregar_modelos, media_softmax_espelhada  # noqa: E402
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
    modelos = carregar_modelos(COMPLEMENTAR)
    y1, p1 = nivel1(modelos)
    y2, p2 = nivel2(modelos)
    campo, xc = fotos_campo()
    p3 = media_softmax_espelhada(modelos, xc).numpy()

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
    tab.to_csv(RESULTS_DIR / "tabelas" / "resposta_grupo.csv", index=False)
    cols = list(tab.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in linha) + " |" for linha in tab.itertuples(index=False)]
    (RESULTS_DIR / "tabelas" / "resposta_grupo.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    print("\nCampo, regra classe ou grupo: respostas em folhas doentes, por pasta:")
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
    lista.to_csv(RESULTS_DIR / "campo" / "resposta_grupo_doentes_ditas_saudaveis.csv", index=False,
                 encoding="utf-8-sig")
    print(f"\nFolhas doentes ditas Saudável: {len(lista)}")
    print(lista.to_string(index=False))


if __name__ == "__main__":
    main()
