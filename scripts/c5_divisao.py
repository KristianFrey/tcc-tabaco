"""C5 — Divisão do TLA raw em treino, validação e teste.

Dois modos:
  kfold   (padrão) validação cruzada estratificada. Cada fold usa 1/k das imagens
          como teste; do restante, uma parte vira validação (para early stopping)
          e o resto, treino. Toda imagem passa pelo teste exatamente uma vez.
  holdout divisão única estratificada (padrão 70/15/15), caso a orientadora prefira.

Saída em results/splits/<modo>/:
  fold_<n>.csv    uma linha por imagem: arquivo, classe, conjunto (treino/validacao/teste)
  resumo.csv      contagem de imagens por classe, conjunto e fold

As listas devem ser versionadas no Git: garantem que todos os experimentos usem
exatamente a mesma divisão.

Uso:
    python scripts/c5_divisao.py                 # k-fold com k=5
    python scripts/c5_divisao.py --k 4
    python scripts/c5_divisao.py --modo holdout
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMG_EXTS, RESULTS_DIR, SEED, TLA_RAW_DIR  # noqa: E402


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
    menor = df["classe"].value_counts().min()
    if menor < k:
        sys.exit(f"A menor classe tem {menor} imagens; use k <= {menor}.")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    folds = []
    for n, (idx_resto, idx_teste) in enumerate(skf.split(df, df["classe"])):
        fold = df.copy()
        fold["conjunto"] = "teste"
        resto = fold.iloc[idx_resto]
        fold.loc[resto.index, "conjunto"] = separar_validacao(resto, frac_val, SEED + n)
        folds.append(fold)
    return folds


def modo_holdout(df: pd.DataFrame, frac_val: float, frac_teste: float) -> list[pd.DataFrame]:
    idx_resto, idx_teste = train_test_split(
        df.index, test_size=frac_teste, stratify=df["classe"], random_state=SEED
    )
    fold = df.copy()
    fold.loc[idx_teste, "conjunto"] = "teste"
    resto = fold.loc[idx_resto]
    # frac_val é relativa ao total; converte para fração do restante
    fold.loc[idx_resto, "conjunto"] = separar_validacao(resto, frac_val / (1 - frac_teste), SEED)
    return [fold]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=TLA_RAW_DIR)
    ap.add_argument("--modo", choices=["kfold", "holdout"], default="kfold")
    ap.add_argument("--k", type=int, default=5, help="número de folds (modo kfold)")
    ap.add_argument("--val", type=float, default=0.15,
                    help="fração para validação (kfold: do que sobra após o teste; holdout: do total)")
    ap.add_argument("--teste", type=float, default=0.15, help="fração para teste (modo holdout)")
    args = ap.parse_args()

    df = listar(args.dir)
    if df.empty:
        sys.exit(f"Nenhuma imagem encontrada em {args.dir}")

    folds = (modo_kfold(df, args.k, args.val) if args.modo == "kfold"
             else modo_holdout(df, args.val, args.teste))

    saida = RESULTS_DIR / "splits" / args.modo
    saida.mkdir(parents=True, exist_ok=True)
    resumos = []
    for n, fold in enumerate(folds):
        fold.to_csv(saida / f"fold_{n}.csv", index=False)
        r = fold.groupby(["classe", "conjunto"]).size().unstack(fill_value=0)
        r = r.reindex(columns=["treino", "validacao", "teste"], fill_value=0)
        r.insert(0, "fold", n)
        resumos.append(r.reset_index())
    resumo = pd.concat(resumos, ignore_index=True)
    resumo["classe"] = resumo["classe"].astype(int)
    resumo = resumo.sort_values(["fold", "classe"])
    resumo.to_csv(saida / "resumo.csv", index=False)

    # Verificações
    if args.modo == "kfold":
        teste_total = pd.concat([f[f["conjunto"] == "teste"] for f in folds])
        assert teste_total["arquivo"].is_unique and len(teste_total) == len(df), \
            "Erro: alguma imagem não aparece exatamente uma vez no teste"
    for fold in folds:
        assert fold["arquivo"].is_unique

    print(f"\n=== Divisão ({args.modo}) ===")
    print(f"Imagens: {len(df)}  |  classes: {df['classe'].nunique()}  |  folds: {len(folds)}  |  seed: {SEED}")
    tot = resumo.groupby("fold")[["treino", "validacao", "teste"]].sum()
    print("\nTotais por fold:")
    print(tot.to_string())
    print("\nMenor número de imagens por classe em cada conjunto (pior caso entre os folds):")
    print(resumo[["treino", "validacao", "teste"]].min().to_string())
    print(f"\nArquivos salvos em {saida}")


if __name__ == "__main__":
    main()