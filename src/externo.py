"""Conjunto externo (Nível 2): fotos públicas do Roboflow, fora da base TLA.

Aqui ficam a correspondência entre as classes de cada conjunto e as do TLA, o manifesto
(quais imagens entram na avaliação e por quê), o recorte 3:2 aplicado a toda foto que não
é do TLA e os datasets usados no treino e na avaliação.
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.config import DATA_DIR, IMG_EXTS

# Pasta de cada conjunto externo
RAIZES = {"v4hx9": DATA_DIR / "externo" / "v4hx9", "h7z8y": DATA_DIR / "externo" / "h7z8y"}

# Classe do conjunto externo → classe do TLA (número da pasta)
MAPEAMENTO = {
    "v4hx9": {
        "yehuobing": 1,             # 野火病  fogo-selvagem
        "heijingbing": 6,           # 黑胫病  canela-preta
        "putonghuayebing": 7,       # 普通花叶病  mosaico comum (TMV)
        "haungguahuayebing": 8,     # 黄瓜花叶病  mosaico do pepino (CMV) [grafia do dataset]
        "malingshuYbingdubing": 9,  # 马铃薯Y病毒病  PVY
    },
    "h7z8y": {
        "wildfire": 1, "Tagetspot": 5, "blackshank": 6,
        "TMV": 7, "CMV": 8, "PVY": 9, "Healthy": 16,
    },
}

# Fotos confirmadas visualmente como a mesma foto do outro conjunto externo, exportada por
# outro projeto do Roboflow com recorte diferente. O hash perceptual de externo_verificar.py
# não pega essas cópias porque o recorte muda demais o hash.
DUPLICATAS_CRUZADAS = {
    "v4hx9": {
        # yehuobing-56: 3 cópias internas no v4hx9; a "mantida" (0fd2a7c0...) também precisa
        # ser excluída, senão sobrevive como incluir=True mesmo com a cópia direta excluída
        "train/yehuobing/yehuobing-56-_jpg.rf.0fd2a7c0fe19d86c34649cf827c244e4.jpg": "h7z8y train/wildfire/yehuobing (56)",
        "train/yehuobing/yehuobing-56-_jpg.rf.c1b8e94b3a016388bfdf990350a12e4d.jpg": "h7z8y train/wildfire/yehuobing (56)",
        "train/heijingbing/heijingbing-31-_jpg.rf.3104850b73a98c7e20bee912dea2d19c.jpg": "h7z8y train/blackshank/heijingbing (31)",
        "train/heijingbing/heijingbing-31-_jpg.rf.4ce922cdd437976a50822df3110a294a.jpg": "h7z8y train/blackshank/heijingbing (31)",
        # heijingbing-18: mesma situação; a mantida do grupo é c956e574...
        "train/heijingbing/heijingbing-18-_jpg.rf.c956e5744682530d4f0f67615b337582.jpg": "h7z8y train/blackshank/heijingbing (18)",
        "train/heijingbing/heijingbing-18-_jpg.rf.a75d8df1a224393d3e2d70151faf9705.jpg": "h7z8y train/blackshank/heijingbing (18)",
        "test/yehuobing/yehuobing-33-_jpg.rf.969c6be775697883eeaa5644abc1485b.jpg": "h7z8y test/wildfire/yehuobing (33)",
    },
}

PASTAS_SPLIT = {"train", "valid", "test", "treino", "validacao", "teste"}


def listar(raiz: Path) -> pd.DataFrame:
    """Lista as imagens de um conjunto externo, com a classe original e o split de cada uma."""
    linhas = []
    for f in sorted(Path(raiz).rglob("*")):
        if not (f.is_file() and f.suffix.lower() in IMG_EXTS):
            continue
        partes = f.relative_to(raiz).parts[:-1]
        split = next((p for p in partes if p.lower() in PASTAS_SPLIT), "")
        classe = next((p for p in reversed(partes) if p.lower() not in PASTAS_SPLIT), "(raiz)")
        linhas.append({"arquivo": f.relative_to(raiz).as_posix(), "classe_original": classe, "split": split})
    return pd.DataFrame(linhas)


def montar_manifesto(raiz: Path, nome: str, csv_duplicatas: Path) -> pd.DataFrame:
    """Diz, para cada imagem, a classe do TLA, o tipo, se ela entra na avaliação e o motivo se não entra."""
    if nome not in MAPEAMENTO:
        raise ValueError(f"Sem mapeamento para '{nome}'. Opções: {list(MAPEAMENTO)}")
    if not csv_duplicatas.exists():
        raise FileNotFoundError(f"{csv_duplicatas} não existe. Rode antes o externo_verificar.py.")

    df = listar(raiz)
    df["classe_tla"] = df["classe_original"].map(MAPEAMENTO[nome]).astype("Int64")
    df["tipo"] = "sem_uso"
    df.loc[df["classe_tla"].notna(), "tipo"] = "conhecida"
    df["incluir"] = df["tipo"] != "sem_uso"
    df["motivo"] = ""
    df.loc[df["tipo"] == "sem_uso", "motivo"] = "classe sem correspondência no TLA"

    # Cópias: mantém a primeira de cada grupo; grupos com rótulos diferentes saem inteiros
    dup = pd.read_csv(csv_duplicatas)
    if not dup.empty:
        dup = dup[["arquivo", "grupo"]]
        df = df.merge(dup, on="arquivo", how="left")
        for _, g in df[df["grupo"].notna()].groupby("grupo"):
            if g["classe_original"].nunique() > 1:
                df.loc[g.index, "incluir"] = False
                df.loc[g.index, "motivo"] = "rótulo conflitante entre cópias da mesma foto"
                continue
            mantida = g["arquivo"].iloc[0]
            outras = g.index[1:]
            df.loc[outras, "incluir"] = False
            df.loc[outras, "motivo"] = f"cópia de {mantida}"
        df = df.drop(columns="grupo")

    # Cópias confirmadas no outro conjunto externo (ver DUPLICATAS_CRUZADAS)
    cruzadas = DUPLICATAS_CRUZADAS.get(nome, {})
    if cruzadas:
        achou = df["arquivo"].isin(cruzadas)
        novas = achou & df["incluir"]  # preserva o motivo se já excluída por outra razão
        df.loc[achou, "incluir"] = False
        df.loc[novas, "motivo"] = df.loc[novas, "arquivo"].map(cruzadas).apply(
            lambda outro: f"duplicata confirmada visualmente: mesma foto de {outro}")

    return df


def recortar_3x2(img: Image.Image) -> Image.Image:
    """Recorte central para a proporção 3:2 (paisagem) usada no treino, sem distorcer."""
    w, h = img.size
    alvo = 1.5
    if w / h > alvo:
        nw = int(round(h * alvo))
        esq = (w - nw) // 2
        return img.crop((esq, 0, esq + nw, h))
    nh = int(round(w / alvo))
    topo = (h - nh) // 2
    return img.crop((0, topo, w, topo + nh))


def gerar_blocos(img: Image.Image, grade: int = 2, sobreposicao: float = 0.3) -> list[Image.Image]:
    """Divide a imagem numa grade `grade` x `grade` de blocos sobrepostos, cada um
    recortado para a proporção 3:2 do TLA (`recortar_3x2`).

    Usado no teste de enquadramento: em vez de reduzir a cena inteira (planta e fundo) ao
    tamanho de entrada da rede, cada bloco cobre só uma parte da foto, imitando a "folha de
    perto" do TLA sem precisar saber onde está a folha doente. Com grade=1 o resultado é um
    único bloco com a imagem inteira.
    """
    w, h = img.size
    passo_x, passo_y = w / grade, h / grade
    cel_w, cel_h = passo_x * (1 + sobreposicao), passo_y * (1 + sobreposicao)
    blocos = []
    for j in range(grade):
        y0 = min(j * passo_y, h - cel_h) if cel_h < h else 0.0
        y1 = min(y0 + cel_h, h)
        for i in range(grade):
            x0 = min(i * passo_x, w - cel_w) if cel_w < w else 0.0
            x1 = min(x0 + cel_w, w)
            blocos.append(recortar_3x2(img.crop((int(x0), int(y0), int(x1), int(y1)))))
    return blocos


class FonteUnificadaDataset(Dataset):
    """As fotos externas reunidas e sem repetição (results/splits/externo_unificado.csv,
    gerado por scripts/externo_unificar.py), só da metade pedida ("treino" ou "teste").

    O rótulo é classe - 1, como no TLADataset. Cada linha diz de qual conjunto a foto veio
    (v4hx9 ou h7z8y).
    """

    def __init__(self, csv_split: Path, conjunto: str, transform):
        if not csv_split.exists():
            raise FileNotFoundError(f"{csv_split} não existe. Rode antes o scripts/externo_unificar.py.")
        df = pd.read_csv(csv_split)
        self.df = df[df["conjunto"] == conjunto].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"Conjunto '{conjunto}' vazio em {csv_split}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        linha = self.df.iloc[i]
        with Image.open(RAIZES[linha["origem"]] / linha["arquivo"]) as im:
            img = recortar_3x2(im.convert("RGB"))
        return self.transform(img), int(linha["classe"]) - 1

    def rotulos(self) -> list[int]:
        return (self.df["classe"].astype(int) - 1).tolist()


class ImagensExternas(Dataset):
    """Fotos externas de uma tabela com as colunas origem e arquivo, para avaliação.

    Entrega (imagem, posição da linha). Os JPEGs são lidos já reduzidos (draft), o que
    acelera a leitura das fotos grandes.
    """

    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        linha = self.df.iloc[i]
        with Image.open(RAIZES[linha["origem"]] / linha["arquivo"]) as im:
            im.draft("RGB", (672, 448))
            img = recortar_3x2(im.convert("RGB"))
        return self.transform(img), i
