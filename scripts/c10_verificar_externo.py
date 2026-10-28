"""C10 — Verificação de um dataset externo antes de usá-lo no Nível 2.

Para uma pasta com uma subpasta por classe (formato "Folder Structure" do Roboflow,
incluindo subpastas train/valid/test, que são percorridas recursivamente), gera:
  1. contagem de imagens por classe;
  2. duplicatas internas (a mesma foto repetida, inclusive espelhada ou redimensionada);
  3. sobreposição com o TLA (imagens do externo que já existem no TLA);
  4. opcionalmente, sobreposição com outro dataset externo (--comparar).

Duplicatas "quase idênticas" são detectadas por hash perceptual (dHash), que resiste a
redimensionamento, compressão e pequenas variações de brilho. Cada imagem externa é
comparada nas quatro orientações (original e espelhamentos), para pegar cópias
aumentadas por flip.

Saída em results/externo/<nome>/:
  classes.csv, duplicatas_internas.csv, sobreposicao_tla.csv [, sobreposicao_<outro>.csv]

Uso:
    python scripts/c10_verificar_externo.py --externo data/externo/v4hx9
    python scripts/c10_verificar_externo.py --externo data/externo/h7z8y --comparar data/externo/v4hx9
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMG_EXTS, RESULTS_DIR, TLA_RAW_DIR  # noqa: E402

LIMIAR = 6  # distância de Hamming (de 64 bits) abaixo da qual duas imagens são "a mesma foto"
PASTAS_SPLIT = {"train", "valid", "test", "treino", "validacao", "teste"}


def dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8), Image.LANCZOS)
    px = g.tobytes()  # modo L: 1 byte por pixel
    bits = 0
    for lin in range(8):
        for col in range(8):
            bits = (bits << 1) | (px[lin * 9 + col] > px[lin * 9 + col + 1])
    return bits


def hashes_orientacoes(img: Image.Image) -> list[int]:
    return [dhash(img), dhash(ImageOps.mirror(img)), dhash(ImageOps.flip(img)),
            dhash(ImageOps.flip(ImageOps.mirror(img)))]


def dist(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def listar(raiz: Path) -> pd.DataFrame:
    linhas = []
    for f in sorted(raiz.rglob("*")):
        if not (f.is_file() and f.suffix.lower() in IMG_EXTS):
            continue
        partes = f.relative_to(raiz).parts[:-1]
        split = next((p for p in partes if p.lower() in PASTAS_SPLIT), "")
        classe = next((p for p in reversed(partes) if p.lower() not in PASTAS_SPLIT), "(raiz)")
        linhas.append({"arquivo": f.relative_to(raiz).as_posix(), "classe": classe, "split": split})
    return pd.DataFrame(linhas)


def calcular_hashes(raiz: Path, df: pd.DataFrame, orientacoes: bool, desc: str) -> list:
    hs = []
    for arq in tqdm(df["arquivo"], desc=desc):
        with Image.open(raiz / arq) as im:
            im = im.convert("RGB")
            hs.append(hashes_orientacoes(im) if orientacoes else [dhash(im)])
    return hs


def cruzar(df_a, hs_a, df_b, hs_b, rotulo_b: str) -> pd.DataFrame:
    pares = []
    for i, ha in enumerate(hs_a):
        for j, hb in enumerate(hs_b):
            d = min(dist(x, hb[0]) for x in ha)
            if d <= LIMIAR:
                pares.append({"arquivo_externo": df_a.at[i, "arquivo"], "classe_externo": df_a.at[i, "classe"],
                              f"arquivo_{rotulo_b}": df_b.at[j, "arquivo"],
                              f"classe_{rotulo_b}": df_b.at[j, "classe"], "distancia": d})
    return pd.DataFrame(pares)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--externo", type=Path, required=True)
    ap.add_argument("--comparar", type=Path, help="outro dataset externo para checar sobreposição")
    args = ap.parse_args()

    nome = args.externo.name
    saida = RESULTS_DIR / "externo" / nome
    saida.mkdir(parents=True, exist_ok=True)

    ext = listar(args.externo)
    if ext.empty:
        sys.exit(f"Nenhuma imagem em {args.externo}")
    cont = ext.groupby(["classe", "split"]).size().unstack(fill_value=0)
    cont["total"] = cont.sum(axis=1)
    cont.to_csv(saida / "classes.csv")
    print(f"\n=== {nome}: {len(ext)} imagens ===")
    print(cont.to_string())

    h_ext = calcular_hashes(args.externo, ext, True, f"Hash {nome}")

    # 1) Duplicatas internas: agrupa imagens que são a mesma foto
    grupo = list(range(len(ext)))

    def raiz_de(i):
        while grupo[i] != i:
            grupo[i] = grupo[grupo[i]]
            i = grupo[i]
        return i

    for i in range(len(ext)):
        for j in range(i + 1, len(ext)):
            if min(dist(x, h_ext[j][0]) for x in h_ext[i]) <= LIMIAR:
                grupo[raiz_de(j)] = raiz_de(i)
    ext["grupo"] = [raiz_de(i) for i in range(len(ext))]
    tam = ext.groupby("grupo")["arquivo"].transform("size")
    dups = ext[tam > 1].sort_values("grupo")
    dups.to_csv(saida / "duplicatas_internas.csv", index=False)
    unicas = ext.drop_duplicates("grupo")
    rotulo_misto = int((ext.groupby("grupo")["classe"].nunique() > 1).sum())
    print(f"\nFotos únicas: {len(unicas)} de {len(ext)} imagens "
          f"({len(ext) - len(unicas)} são cópias/variações). Grupos com classes diferentes: {rotulo_misto}")
    print("Fotos únicas por classe:")
    print(unicas.groupby("classe").size().to_string())

    # 2) Sobreposição com o TLA
    tla = listar(TLA_RAW_DIR)
    h_tla = calcular_hashes(TLA_RAW_DIR, tla, False, "Hash TLA")
    sob = cruzar(ext, h_ext, tla, h_tla, "tla")
    sob.to_csv(saida / "sobreposicao_tla.csv", index=False)
    n_sob = sob["arquivo_externo"].nunique() if not sob.empty else 0
    print(f"\nImagens do {nome} que também estão no TLA: {n_sob}")

    # 3) Sobreposição com outro externo
    if args.comparar:
        outro = listar(args.comparar)
        h_outro = calcular_hashes(args.comparar, outro, False, f"Hash {args.comparar.name}")
        sob2 = cruzar(ext, h_ext, outro, h_outro, args.comparar.name)
        sob2.to_csv(saida / f"sobreposicao_{args.comparar.name}.csv", index=False)
        n2 = sob2["arquivo_externo"].nunique() if not sob2.empty else 0
        print(f"Imagens do {nome} que também estão no {args.comparar.name}: {n2}")

    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()