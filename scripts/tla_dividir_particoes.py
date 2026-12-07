"""Divide a base TLA em 5 partições estratificadas para a validação cruzada.

Cada partição usa 1/5 das imagens como teste; do restante, 15% vira validação (para a parada
antecipada) e o resto, treino. Toda imagem passa pelo teste exatamente uma vez. A semente é
fixa (SEED em src/config.py), então todas as arquiteturas usam a mesma divisão.

Saída em results/splits/kfold/:
  fold_<n>.csv    uma linha por imagem: arquivo, classe, conjunto (treino/validacao/teste)
  resumo.csv      contagem de imagens por classe, conjunto e partição

Uso:
    python scripts/tla_dividir_particoes.py
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMG_EXTS, RESULTS_DIR, SEED, TLA_RAW_DIR  # noqa: E402

## Percorre as subpastas e anota o arquivo e a pasta
def listar(raiz: Path) -> pd.DataFrame:
    linhas = []
    for pasta in sorted((p for p in raiz.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
        for f in sorted(pasta.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                linhas.append({"arquivo": f.relative_to(raiz).as_posix(), "classe": pasta.name})
    return pd.DataFrame(linhas)


def separar_validacao(df: pd.DataFrame, frac_val: float, seed: int) -> pd.Series:
    """Separa, de forma estratificada, uma parte do conjunto para validação."""
    idx_tr, idx_val = train_test_split(
        df.index, test_size=frac_val, stratify=df["classe"], random_state=seed
    )
    conjunto = pd.Series("treino", index=df.index)
    conjunto.loc[idx_val] = "validacao"
    return conjunto


def modo_kfold(df: pd.DataFrame, k: int, frac_val: float) -> list[pd.DataFrame]:
    ## Pega o menor valor de classe e verififca se ela é maior que k
    menor = df["classe"].value_counts().min()
    if menor < k:
        sys.exit(f"A menor classe tem {menor} imagens; use k <= {menor}.")
    
    ## Embaralha as classes por pasta para definir as de treino 15%
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    folds = []
    for n, (idx_resto, idx_teste) in enumerate(skf.split(df, df["classe"])):
        fold = df.copy()
        fold["conjunto"] = "teste"
        ## O que restou daquela classe que não foi para k, será o resto
        resto = fold.iloc[idx_resto]
        ## O resto é sorteado entre treino e validação. 15% validação 70% teste
        fold.loc[resto.index, "conjunto"] = separar_validacao(resto, frac_val, SEED + n)
        folds.append(fold)
    return folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=TLA_RAW_DIR)
    ap.add_argument("--k", type=int, default=5, help="número de partições")
    ap.add_argument("--val", type=float, default=0.15, help="fração para validação, do que sobra após o teste")
    args = ap.parse_args()

    df = listar(args.dir)
    if df.empty:
        sys.exit(f"Nenhuma imagem encontrada em {args.dir}")

    folds = modo_kfold(df, args.k, args.val)

    saida = RESULTS_DIR / "splits" / "kfold"
    saida.mkdir(parents=True, exist_ok=True)
    resumos = []
    for n, fold in enumerate(folds):
        fold.to_csv(saida / f"fold_{n}.csv", index=False)
        r = fold.groupby(["classe", "conjunto"]).size().unstack(fill_value=0)
        r = r.reindex(columns=["treino", "validacao", "teste"], fill_value=0)
        r.insert(0, "fold", n)
        resumos.append(r.reset_index())
    ## Grava em csv o sorteio
    resumo = pd.concat(resumos, ignore_index=True)
    resumo["classe"] = resumo["classe"].astype(int)
    resumo = resumo.sort_values(["fold", "classe"])
    resumo.to_csv(saida / "resumo.csv", index=False)

    # Verificações
    teste_total = pd.concat([f[f["conjunto"] == "teste"] for f in folds])
    assert teste_total["arquivo"].is_unique and len(teste_total) == len(df), \
        "Erro: alguma imagem não aparece exatamente uma vez no teste"

    print("\n=== Divisão em partições ===")
    print(f"Imagens: {len(df)}  |  classes: {df['classe'].nunique()}  |  partições: {len(folds)}  |  seed: {SEED}")
    tot = resumo.groupby("fold")[["treino", "validacao", "teste"]].sum()
    print("\nTotais por partição:")
    print(tot.to_string())
    print("\nMenor número de imagens por classe em cada conjunto (pior caso entre as partições):")
    print(resumo[["treino", "validacao", "teste"]].min().to_string())
    print(f"\nArquivos salvos em {saida}")


if __name__ == "__main__":
    main()