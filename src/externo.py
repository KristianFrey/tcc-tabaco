"""Datasets externos (Nível 2): mapeamento de classes e manifesto de imagens.

O manifesto registra, para cada imagem, se ela entra no teste e por quê.
Nada é apagado: as exclusões ficam documentadas.
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from src.config import DATA_DIR, IMG_EXTS

# Pasta de cada dataset externo
RAIZES = {"v4hx9": DATA_DIR / "externo" / "v4hx9", "h7z8y": DATA_DIR / "externo" / "h7z8y"}

# Classe do dataset externo → classe do TLA (número da pasta)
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

# Classes sem correspondência no TLA: não entram nas métricas, só na análise D10
DESCONHECIDAS = {
    "v4hx9": {
        "qingkubing": "Murcha bacteriana",     # 青枯病
        "jiaobanbing": "Mancha angular",       # 角斑病
        "wulishanghai": "Dano físico",         # 物理伤害
        "yanqingchong": "Lagarta-do-tabaco",   # 烟青虫
        "baixingbing": "Baixingbing (白星病)",  # a verificar
    },
    "h7z8y": {"bacterialwilt": "Murcha bacteriana"},
}

# Fotos confirmadas visualmente (D9) como a mesma foto de outro dataset externo, exportada
# por outro projeto Roboflow com recorte diferente — o hash perceptual do C10 não pega isso
# porque o recorte muda demais o dHash. Excluídas para o outro dataset continuar sendo um
# teste independente quando este entrar no treino.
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
    """Lista as imagens de um dataset externo, com a classe original e o split de cada uma."""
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
        raise FileNotFoundError(f"{csv_duplicatas} não existe. Rode antes o c10_verificar_externo.py.")

    df = listar(raiz)
    mapa, desc = MAPEAMENTO[nome], DESCONHECIDAS.get(nome, {})
    df["classe_tla"] = df["classe_original"].map(mapa).astype("Int64")
    df["tipo"] = "sem_uso"
    df.loc[df["classe_original"].isin(desc), "tipo"] = "desconhecida"
    df.loc[df["classe_tla"].notna(), "tipo"] = "conhecida"
    df["incluir"] = df["tipo"] != "sem_uso"
    df["motivo"] = ""
    df.loc[df["tipo"] == "sem_uso", "motivo"] = "classe sem uso (sem rótulo ou fora do escopo)"
    df.loc[df["tipo"] == "desconhecida", "motivo"] = "classe sem correspondência no TLA (só análise D10)"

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

    # Duplicatas confirmadas com outro dataset externo (ver DUPLICATAS_CRUZADAS)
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

    Ideia (D6b): em vez de reduzir a cena inteira (planta + fundo) para o tamanho de
    entrada da rede, cada bloco cobre só uma fração da imagem, imitando o enquadramento
    de "folha de perto" do TLA sem precisar saber onde a folha doente está. Com
    grade=1 o resultado é um único bloco igual ao usado no D6 (imagem inteira).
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


class ExternoDataset(Dataset):
    """D9 — lê o manifesto de um dataset externo (results/nivel2/<nome>/manifesto.csv) e
    entrega as imagens "conhecida" e incluídas, para usar como dado extra de treino.

    O rótulo é classe_tla - 1, na mesma convenção do TLADataset (classes 0 a 15).
    """

    def __init__(self, raiz: Path, manifesto_csv: Path, transform):
        if not manifesto_csv.exists():
            raise FileNotFoundError(
                f"{manifesto_csv} não existe. Rode antes o scripts/d6_nivel2.py para gerar o manifesto.")
        df = pd.read_csv(manifesto_csv)
        self.df = df[(df["tipo"] == "conhecida") & df["incluir"]].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"Nenhuma imagem 'conhecida' e incluída em {manifesto_csv}")
        self.raiz = Path(raiz)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        linha = self.df.iloc[i]
        with Image.open(self.raiz / linha["arquivo"]) as im:
            img = recortar_3x2(im.convert("RGB"))
        return self.transform(img), int(linha["classe_tla"]) - 1

    def rotulos(self) -> list[int]:
        return (self.df["classe_tla"].astype(int) - 1).tolist()


class FonteUnificadaDataset(Dataset):
    """D9c — lê a fonte externa unificada (scripts/d9c_unificar.py, results/splits/
    externo_unificado.csv), já deduplicada por chave entre v4hx9 e h7z8y, e entrega só o
    conjunto pedido ("treino" ou "teste"). O rótulo é classe - 1, mesma convenção do
    TLADataset. Cada linha traz sua própria origem (v4hx9/h7z8y), por isso as imagens vêm
    de raízes diferentes dentro do mesmo dataset.
    """

    def __init__(self, csv_split: Path, conjunto: str, transform):
        if not csv_split.exists():
            raise FileNotFoundError(f"{csv_split} não existe. Rode antes o scripts/d9c_unificar.py.")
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
