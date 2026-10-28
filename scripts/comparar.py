"""D4 — Tabela comparativa das arquiteturas e escolha do modelo final.

Junta, para cada experimento em results/experimentos/:
  - as métricas de validação da época escolhida pela parada antecipada
    (critério de seleção do modelo, conforme o plano);
  - as métricas de teste (resultado final, média ± desvio entre folds);
  - o tempo de treino.

Também monta a comparação do F1 por classe entre os experimentos.

Saídas em results/tabelas/:
  d4_comparacao.csv / .md        uma linha por experimento
  d4_por_classe.csv / .md        uma linha por classe, uma coluna por experimento

Uso:
    python scripts/comparar.py
    python scripts/comparar.py --experimentos 20260922-0921_mobilenet_v2_finetune_ft ...
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR  # noqa: E402


def metricas_validacao(pasta: Path) -> dict:
    """Para cada fold, pega a época de menor perda de validação na última fase
    treinada (o estado que o script de treino restaurou) e resume os folds."""
    caminho = pasta / "log_epocas.csv"
    if not caminho.exists():
        return {}
    log = pd.read_csv(caminho)
    melhores = []
    for fold, g in log.groupby("fold"):
        ultima_fase = g["fase"].iloc[-1]
        g = g[g["fase"] == ultima_fase]
        melhores.append(g.loc[g["perda_val"].idxmin()])
    m = pd.DataFrame(melhores)
    return {
        "epoca_escolhida_media": round(m["epoca"].mean(), 1),
        "f1_val_media": round(m["f1_val"].mean(), 4),
        "f1_val_dp": round(m["f1_val"].std(ddof=1), 4) if len(m) > 1 else 0.0,
        "acc_val_media": round(m["acc_val"].mean(), 4),
    }


def tabela_markdown(df: pd.DataFrame) -> str:
    cab = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    linhas = ["| " + " | ".join(str(v) for v in linha) + " |" for linha in df.values]
    return "\n".join([cab, sep, *linhas])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimentos", nargs="*", help="ids a incluir (padrão: todos)")
    args = ap.parse_args()

    planilha = RESULTS_DIR / "experimentos.csv"
    if not planilha.exists():
        sys.exit(f"Não encontrei {planilha}")
    exp = pd.read_csv(planilha).drop_duplicates("id", keep="last")
    if args.experimentos:
        exp = exp[exp["id"].isin(args.experimentos)]

    linhas, por_classe = [], {}
    for _, e in exp.iterrows():
        pasta = RESULTS_DIR / "experimentos" / e["id"]
        val = metricas_validacao(pasta)
        linhas.append({
            "experimento": e["id"],
            "arquitetura": e["arquitetura"],
            "modo": e["modo"],
            "época escolhida (média)": val.get("epoca_escolhida_media", ""),
            "F1 val": f"{val.get('f1_val_media', float('nan')):.3f} ± {val.get('f1_val_dp', 0):.3f}",
            "acurácia teste": f"{e['acuracia_media']:.3f} ± {e['acuracia_dp']:.3f}",
            "F1 macro teste": f"{e['f1_macro_media']:.3f} ± {e['f1_macro_dp']:.3f}",
            "acurácia balanceada": f"{e['acuracia_balanceada_media']:.3f} ± {e['acuracia_balanceada_dp']:.3f}",
            "minutos": e["minutos"],
        })
        pc = pasta / "por_classe.csv"
        if pc.exists():
            d = pd.read_csv(pc)
            por_classe.setdefault("classe", d["classe"])
            por_classe.setdefault("nome", d["nome"])
            por_classe.setdefault("suporte", d["suporte"])
            # Inclui o id do experimento na chave: "arquitetura (modo)" sozinho colide
            # quando dois experimentos compartilham arquitetura+modo (ex. vários
            # "mobilenet_v2 (finetune)" com tags D9/D9c diferentes), e a atribuição a
            # seguir sobrescreveria uma coluna silenciosamente, criando F1 errado na tabela.
            chave = f"{e['id']} — {e['arquitetura']} ({e['modo']})"
            if chave in por_classe:
                sys.exit(f"Chave repetida em d4_por_classe: '{chave}' já foi preenchida por "
                          f"outro experimento. Corrija os ids em {planilha} antes de continuar.")
            por_classe[chave] = d["f1"].round(3)

    saida = RESULTS_DIR / "tabelas"
    saida.mkdir(exist_ok=True)
    comp = pd.DataFrame(linhas)
    comp.to_csv(saida / "d4_comparacao.csv", index=False)
    (saida / "d4_comparacao.md").write_text(tabela_markdown(comp), encoding="utf-8")
    print("\n=== Comparação dos experimentos ===")
    print(comp.to_string(index=False))

    if por_classe:
        pc = pd.DataFrame(por_classe)
        colunas = [c for c in pc.columns if c not in ("classe", "nome", "suporte")]
        pc["melhor"] = pc[colunas].idxmax(axis=1)
        pc.to_csv(saida / "d4_por_classe.csv", index=False)
        (saida / "d4_por_classe.md").write_text(tabela_markdown(pc), encoding="utf-8")
        print("\n=== F1 por classe ===")
        print(pc.to_string(index=False))

    print(f"\nTabelas salvas em {saida}")


if __name__ == "__main__":
    main()