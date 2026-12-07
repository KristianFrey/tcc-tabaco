"""Compara experimentos na base TLA, no geral e no F1 de cada classe.

Junta, para cada experimento de results/experimentos.csv:
  - as métricas de validação da época escolhida pela parada antecipada;
  - as métricas de teste (média ± desvio-padrão das 5 partições);
  - o tempo de treino.

Saídas em results/tabelas/:
  tla_comparacao_arquiteturas.csv / .md        uma linha por experimento
  tla_comparacao_arquiteturas_por_classe.csv        uma linha por classe, uma coluna por experimento

Uso (as quatro configurações comparadas no texto):
    python scripts/comparar_arquiteturas.py --experimentos 20260922-0829_mobilenet_v2_congelado_baseline \\
        20260922-0921_mobilenet_v2_finetune_ft 20260922-1113_efficientnet_b0_finetune_ft \\
        20260922-1404_resnet50_finetune_ft
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR  # noqa: E402


def metricas_validacao(pasta: Path) -> dict:
    """Para cada partição, pega a época de menor perda de validação na última fase
    treinada (o estado que o treino manteve) e resume as partições."""
    caminho = pasta / "log_epocas.csv"
    if not caminho.exists():
        return {}
    log = pd.read_csv(caminho)
    melhores = []
    ## Para cada partição, fica só com a última fase (congelada ou ajuste fino)
    for fold, g in log.groupby("fold"):
        ultima_fase = g["fase"].iloc[-1]
        g = g[g["fase"] == ultima_fase]
        ## Pega a época de menor perda na validação, que é a que o treino manteve
        melhores.append(g.loc[g["perda_val"].idxmin()])
    m = pd.DataFrame(melhores)
    ## Média dessas épocas nas 5 partições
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

    ## Lê a planilha com uma linha por experimento, gravada pelo treinar.py
    planilha = RESULTS_DIR / "experimentos.csv"
    if not planilha.exists():
        sys.exit(f"Não encontrei {planilha}")
    exp = pd.read_csv(planilha)
    ## Fica só com as arquiteturas pedidas
    if args.experimentos:
        exp = exp[exp["id"].isin(args.experimentos)]

    ## Cria o rótulo com a arquitetura + finetuning/congelado
    rotulos = exp["arquitetura"] + " (" + exp["modo"] + ")"
    ## Compara os rótulos e vê se tem algum duplicado para tratar
    if rotulos.duplicated().any():
        rotulos = exp["id"] + " — " + rotulos

    linhas, por_classe = [], {}
    ## Percorre os experimentos
    for (_, e), rotulo in zip(exp.iterrows(), rotulos):
        pasta = RESULTS_DIR / "experimentos" / e["id"]
        ## Busca as métricas de validação (média das 5 folds do finetuning), tiradas do log_epocas.csv
        val = metricas_validacao(pasta)
        ## Métricas de teste (média ± desvio das 5 partições)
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
        ## F1 por classe do experimento (com as 696 previsões juntas), uma coluna por experimento
        pc = pasta / "por_classe.csv"
        if pc.exists():
            d = pd.read_csv(pc)
            por_classe.setdefault("classe", d["classe"])
            por_classe.setdefault("nome", d["nome"])
            por_classe.setdefault("suporte", d["suporte"])
            por_classe[rotulo] = d["f1"].round(3)

    ## Grava a tabela geral (Tabela 5) em csv e md
    saida = RESULTS_DIR / "tabelas"
    saida.mkdir(exist_ok=True)
    comp = pd.DataFrame(linhas)
    comp.to_csv(saida / "tla_comparacao_arquiteturas.csv", index=False)
    (saida / "tla_comparacao_arquiteturas.md").write_text(tabela_markdown(comp), encoding="utf-8")
    print("\n=== Comparação dos experimentos ===")
    print(comp.to_string(index=False))

    if por_classe:
        pc = pd.DataFrame(por_classe)
        colunas = [c for c in pc.columns if c not in ("classe", "nome", "suporte")]
        ## Marca qual experimento teve o maior F1 em cada classe e grava a tabela por classe
        pc["melhor"] = pc[colunas].idxmax(axis=1)
        pc.to_csv(saida / "tla_comparacao_arquiteturas_por_classe.csv", index=False)
        print("\n=== F1 por classe ===")
        print(pc.to_string(index=False))

    print(f"\nTabelas salvas em {saida}")


if __name__ == "__main__":
    main()