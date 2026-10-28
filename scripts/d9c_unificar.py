"""D9c — fonte externa unificada: junta v4hx9 e h7z8y nas classes mapeadas, deduplicando
por chave normalizada (doença em pinyin + número), e reserva 50% por chave como teste.

Por quê: a checagem por chave (D9, revisão de método) mostrou que v4hx9 e h7z8y são, nas
5 classes que os dois compartilham, quase o mesmo banco de fotos reembalado por dois
projetos Roboflow diferentes (94,8% de sobreposição por chave; 5 de 5 pares sorteados
confirmados visualmente como a mesma foto/cena). Treinar com um e testar no outro não mede
generalização — mede memorização.

Esta fonte unificada junta as duas, deduplica por chave (fica a foto do v4hx9 quando as
duas existem — mesma foto, geralmente com mais resolução/menos recorte), e separa 50% por
chave como teste de fato independente. Fotos sem chave reconhecível (Healthy/Tagetspot do
h7z8y, vindas de outra origem: nomes como "images_jpg...", "healthy-18-...") entram do
mesmo jeito, com o próprio caminho como identificador único — não há como duplicar o que
não tem par.

Saída: results/splits/externo_unificado.csv
  colunas: chave, origem, arquivo, classe, conjunto (treino/teste)

Uso:
    python scripts/d9c_unificar.py
"""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR, SEED  # noqa: E402
from src.externo import montar_manifesto  # noqa: E402

FONTES = {"v4hx9": Path("data/externo/v4hx9"), "h7z8y": Path("data/externo/h7z8y")}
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
    for origem, raiz in FONTES.items():
        man = montar_manifesto(raiz, origem, RESULTS_DIR / "externo" / origem / "duplicatas_internas.csv")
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
