"""Inventário da base TLA (data/tla_raw/, uma subpasta por classe).

Gera em results/:
  tla_imagens.csv             dimensões, formato e hash MD5 de cada imagem
  tla_inventario_classes.csv  número de imagens por classe
  tla_duplicatas.csv          imagens com o mesmo conteúdo (mesmo hash)
  tla_invalidas.csv           arquivos que não abriram como imagem (só se houver)

Uso:
    python scripts/tla_inventario.py
    python scripts/tla_inventario.py --dir caminho/para/tla_raw
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMG_EXTS, RESULTS_DIR, TLA_RAW_DIR  # noqa: E402

TOTAL_ARTIGO = 1430       # Lin et al. (2024), Frontiers in Plant Science
TOTAL_HUGGINGFACE = 1570  # TPDD_Honglin_CLS


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=TLA_RAW_DIR)
    args = ap.parse_args()
    raiz: Path = args.dir

    if not raiz.exists():
        sys.exit(f"Pasta não encontrada: {raiz}\nColoque o TLA raw em data/tla_raw/ ou use --dir.")

    classes = sorted(p for p in raiz.iterdir() if p.is_dir())
    if not classes:
        sys.exit(f"Nenhuma subpasta de classe em {raiz}. Confira a estrutura do dataset.")

    arquivos = [(c.name, f) for c in classes for f in c.rglob("*")
                if f.is_file() and f.suffix.lower() in IMG_EXTS]

    linhas, invalidas = [], []
    for classe, f in tqdm(arquivos, desc="Lendo imagens"):
        try:
            with Image.open(f) as im:
                largura, altura = im.size
                modo, formato = im.mode, im.format
        except Exception as e:  # arquivo corrompido ou que não é imagem
            invalidas.append({"classe": classe, "arquivo": str(f.relative_to(raiz)), "erro": str(e)})
            continue
        linhas.append({
            "classe": classe,
            "arquivo": str(f.relative_to(raiz)),
            "largura": largura,
            "altura": altura,
            "modo": modo,
            "formato": formato,
            "md5": md5(f),
        })

    if not linhas:
        sys.exit("Nenhuma imagem válida encontrada.")

    df = pd.DataFrame(linhas)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "tla_imagens.csv", index=False)

    cont = (df.groupby("classe").size().rename("n_imagens").reset_index()
              .sort_values("n_imagens", ascending=False))
    cont["percentual"] = (100 * cont["n_imagens"] / cont["n_imagens"].sum()).round(1)
    cont.to_csv(RESULTS_DIR / "tla_inventario_classes.csv", index=False)

    dup = df[df.duplicated("md5", keep=False)].sort_values("md5")
    dup.to_csv(RESULTS_DIR / "tla_duplicatas.csv", index=False)
    n_mistas = int((dup.groupby("md5")["classe"].nunique() > 1).sum())

    if invalidas:
        pd.DataFrame(invalidas).to_csv(RESULTS_DIR / "tla_invalidas.csv", index=False)

    print("\n=== Inventário da base TLA ===")
    print(f"Pasta: {raiz}")
    print(f"Classes encontradas: {len(classes)} (esperado: 16)")
    print(f"Imagens válidas: {len(df)}  |  artigo: {TOTAL_ARTIGO}  |  Hugging Face: {TOTAL_HUGGINGFACE}")
    print(f"Arquivos inválidos: {len(invalidas)}")
    print(f"Grupos de duplicatas: {dup['md5'].nunique()} ({len(dup)} arquivos)"
          f" — com classes diferentes: {n_mistas}")
    print(f"Maior/menor classe: {cont['n_imagens'].max()} / {cont['n_imagens'].min()} imagens"
          f" (razão {cont['n_imagens'].max() / cont['n_imagens'].min():.1f}x)")
    print(f"Resoluções distintas: {df.groupby(['largura', 'altura']).ngroups}"
          f"  |  largura {df['largura'].min()}–{df['largura'].max()} px,"
          f" altura {df['altura'].min()}–{df['altura'].max()} px")
    print("\nImagens por classe:")
    print(cont.to_string(index=False))
    print(f"\nCSVs salvos em {RESULTS_DIR}")


if __name__ == "__main__":
    main()
