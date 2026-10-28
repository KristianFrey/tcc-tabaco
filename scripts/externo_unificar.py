"""Reúne os dois conjuntos externos, tira as fotos repetidas e divide o resultado ao meio.

Nas 5 classes que têm em comum, o v4hx9 e o h7z8y são quase as mesmas fotos, exportadas por
dois projetos diferentes do Roboflow (sobreposição de 94,8% pelo nome original; 5 de 5 pares
sorteados confirmados visualmente como a mesma foto). Por isso os dois viram uma fonte só.

Cada foto ganha uma chave tirada do nome do arquivo original (doença em pinyin + número, por
exemplo "yehuobing_56"). Fotos com a mesma chave são a mesma foto, e fica a do v4hx9 (em geral
com mais resolução e menos recorte). Fotos sem chave reconhecível (as saudáveis e as de
mancha-alvo do h7z8y, que vêm de outra origem) entram com o próprio caminho como chave.

As 460 fotos que sobram são divididas ao meio, de forma estratificada por classe: a metade
"treino" entra só no modelo complementar, e a metade "teste" serve para comparar os modelos.

Saída: results/splits/externo_unificado.csv (colunas chave, origem, arquivo, classe, conjunto)

Uso:
    python scripts/externo_unificar.py
"""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR, SEED  # noqa: E402
from src.externo import RAIZES, montar_manifesto  # noqa: E402

PADRAO_V4 = re.compile(r"^([A-Za-z]+)-(\d+)-")
PADRAO_H7 = re.compile(r"^([A-Za-z]+) \((\d+)\)")
PRIORIDADE = {"v4hx9": 0, "h7z8y": 1}  # em caso de mesma chave, fica a foto do v4hx9


def extrair_chave(origem: str, arquivo: str) -> str:
    nome = Path(arquivo).name
    padrao = PADRAO_V4 if origem == "v4hx9" else PADRAO_H7
    m = padrao.match(nome)
    if m:
        return f"{m.group(1).lower()}_{int(m.group(2))}"
    return f"{origem}:{arquivo}"  # sem padrão reconhecido: chave já é única, nada a deduplicar


def main() -> None:
    linhas = []
    for origem, raiz in RAIZES.items():
        man = montar_manifesto(raiz, origem, RESULTS_DIR / "externo" / "verificacao" / origem / "duplicatas_internas.csv")
        con = man[(man["tipo"] == "conhecida") & man["incluir"]]
        for _, row in con.iterrows():
            linhas.append({"origem": origem, "arquivo": row["arquivo"], "classe": int(row["classe_tla"]),
                           "chave": extrair_chave(origem, row["arquivo"])})
    df = pd.DataFrame(linhas)
    print(f"Total antes de deduplicar: {len(df)} ({df['origem'].value_counts().to_dict()})")

    # Checa se as duas fontes concordam na classe quando a chave é a mesma
    conflito = df.groupby("chave")["classe"].nunique()
    chaves_conflito = conflito[conflito > 1].index
    if len(chaves_conflito):
        print(f"AVISO: {len(chaves_conflito)} chaves com classe divergente entre fontes — removidas:")
        print(df[df["chave"].isin(chaves_conflito)].sort_values("chave").to_string(index=False))
        df = df[~df["chave"].isin(chaves_conflito)]

    # Deduplica por chave: prioriza v4hx9; dentro da mesma origem, escolha determinística
    df["prioridade"] = df["origem"].map(PRIORIDADE)
    df = df.sort_values(["chave", "prioridade", "arquivo"])
    dedup = df.drop_duplicates(subset="chave", keep="first").drop(columns="prioridade").reset_index(drop=True)
    print(f"Depois de deduplicar por chave: {len(dedup)} imagens "
          f"({dedup['origem'].value_counts().to_dict()})")
    print(dedup.groupby(["classe", "origem"]).size().unstack(fill_value=0).to_string())

    # Divisão 50/50 por chave, estratificada por classe
    treino, teste = train_test_split(dedup, test_size=0.5, stratify=dedup["classe"], random_state=SEED)
    dedup["conjunto"] = "treino"
    dedup.loc[teste.index, "conjunto"] = "teste"

    # Nenhuma chave pode aparecer nos dois lados (garantido por construção: 1 linha por chave)
    assert dedup["chave"].is_unique
    assert set(dedup.loc[dedup["conjunto"] == "treino", "chave"]).isdisjoint(
        dedup.loc[dedup["conjunto"] == "teste", "chave"])

    saida = RESULTS_DIR / "splits" / "externo_unificado.csv"
    saida.parent.mkdir(parents=True, exist_ok=True)
    dedup[["chave", "origem", "arquivo", "classe", "conjunto"]].to_csv(saida, index=False)

    print(f"\n=== Divisão treino/teste (por chave, estratificada, seed={SEED}) ===")
    print(dedup.groupby(["classe", "conjunto"]).size().unstack(fill_value=0).to_string())
    print(f"\nArquivo em {saida}")


if __name__ == "__main__":
    main()
