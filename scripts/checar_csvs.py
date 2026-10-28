"""Teste de sanidade dos CSVs de resultado (rodar a qualquer momento, não só depois de
uma renomeação de classe): confere, em todo results/*.csv e toda matriz_confusao*.csv,

  1. que "nome" (ou "nome_previsto"/"segunda_opcao") bate com o CLASSES_CURTO atual —
     não com o que estava gravado no arquivo;
  2. que nenhuma classe está faltando ou duplicada nas tabelas/matrizes que deveriam
     cobrir as 16 classes;
  3. que a soma de "suporte" (tabelas) ou de todas as células (matrizes 16×16) bate
     com o total de imagens do TLA — contado direto das pastas, não de outro CSV.

Não depende de nenhum experimento específico: decide o que checar pelas colunas (ou,
no caso das matrizes, pelos próprios rótulos das colunas) de cada arquivo, então
continua valendo para experimentos e datasets novos sem precisar editar este script.

Uso:
    python scripts/checar_csvs.py
Sai com código 0 e "tudo certo" se não achar nada; senão lista os problemas e sai com 1.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import IMG_EXTS, RESULTS_DIR, TLA_RAW_DIR  # noqa: E402

NOMES_VALIDOS = set(CLASSES_CURTO.values())
PARES_ID_NOME = [("classe", "nome"), ("classe_prevista", "nome_previsto")]
COLUNAS_SO_NOME = ["segunda_opcao"]  # só dá pra checar associação (não está o número ao lado)


def total_tla() -> int:
    """Total de imagens no TLA raw, contado direto das pastas — não depende de nenhum CSV."""
    total = 0
    for pasta in TLA_RAW_DIR.iterdir():
        if pasta.is_dir() and pasta.name in CLASSES_CURTO:
            total += sum(1 for f in pasta.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
    return total


def checar_pares_nome(df: pd.DataFrame, rel: str, problemas: list[str]) -> None:
    for col_id, col_nome in PARES_ID_NOME:
        if col_id not in df.columns or col_nome not in df.columns:
            continue
        for i, linha in df.iterrows():
            classe = linha[col_id]
            if pd.isna(classe):
                continue
            esperado = CLASSES_CURTO.get(str(int(classe)))
            if esperado is None:
                problemas.append(f"{rel}: linha {i} tem {col_id}={classe}, fora de 1..16")
            elif linha[col_nome] != esperado:
                problemas.append(f"{rel}: linha {i} tem {col_nome}='{linha[col_nome]}', "
                                  f"esperado '{esperado}' (classe {classe} em '{col_id}')")
    for col in COLUNAS_SO_NOME:
        if col not in df.columns:
            continue
        for nome in sorted(set(df[col].dropna()) - NOMES_VALIDOS):
            problemas.append(f"{rel}: '{col}' tem '{nome}', que não é nenhum nome de CLASSES_CURTO")


def checar_coluna_classe(df: pd.DataFrame, rel: str, problemas: list[str], total_esperado: int) -> None:
    if "classe" not in df.columns:
        return
    if len(df) > 16:
        return  # listagem por imagem/fold (ex.: previsoes.csv, splits/*), não por classe
    numerico = pd.to_numeric(df["classe"], errors="coerce")
    if numerico.notna().mean() < 0.5:
        return  # "classe" aqui não é o número 1..16 (ex.: nome da pasta em externo/verificacao/*/classes.csv)
    classes = numerico.dropna().astype(int)

    dup = sorted(set(classes[classes.duplicated()]))
    if dup:
        problemas.append(f"{rel}: classe repetida: {dup}")

    fora = sorted(set(classes) - set(range(1, 17)))
    if fora:
        problemas.append(f"{rel}: classe fora do intervalo 1..16: {fora}")

    cobre_16 = set(classes) == set(range(1, 17))
    if "suporte" in df.columns:
        if cobre_16:
            soma = int(df["suporte"].sum())
            if soma != total_esperado:
                problemas.append(f"{rel}: soma de 'suporte' = {soma}, esperado {total_esperado}")
        else:
            faltando = sorted(set(range(1, 17)) - set(classes))
            problemas.append(f"{rel}: tem coluna 'suporte' mas só cobre as classes "
                              f"{sorted(set(classes))} (faltam {faltando}) -- confira se é esperado")


def eh_matriz(colunas: list[str]) -> bool:
    """Heurística: se toda coluna de dado (a primeira é o rótulo do índice) é um nome
    de CLASSES_CURTO, é uma matriz de confusão, não importa o nome do arquivo."""
    return len(colunas) >= 3 and all(c in NOMES_VALIDOS for c in colunas[1:])


def checar_matriz(df: pd.DataFrame, rel: str, problemas: list[str], total_esperado: int,
                   deve_ser_completa: bool) -> None:
    """deve_ser_completa: só as matrizes results/experimentos/*/matriz_confusao.csv cobrem
    o TLA inteiro (validação cruzada nas 16 classes); as do conjunto externo têm nas linhas só
    as classes presentes nele, embora as colunas sejam sempre as 16, e isso é esperado."""
    cols_ruins = [c for c in df.columns if c not in NOMES_VALIDOS]
    idx_ruins = [i for i in df.index if i not in NOMES_VALIDOS]
    if cols_ruins:
        problemas.append(f"{rel}: colunas da matriz fora de CLASSES_CURTO: {cols_ruins}")
    if idx_ruins:
        problemas.append(f"{rel}: linhas da matriz fora de CLASSES_CURTO: {idx_ruins}")
    if len(set(df.columns)) != len(df.columns):
        problemas.append(f"{rel}: coluna repetida na matriz")
    if len(set(df.index)) != len(df.index):
        problemas.append(f"{rel}: linha repetida na matriz")

    if not deve_ser_completa:
        return
    if set(df.columns) == NOMES_VALIDOS:  # matriz "cheia": as 16 classes devem estar nas linhas também
        faltando = sorted(NOMES_VALIDOS - set(df.index))
        if faltando:
            problemas.append(f"{rel}: matriz com as 16 colunas mas faltam linhas: {faltando}")
        else:
            soma = int(pd.to_numeric(df.to_numpy().ravel(), errors="coerce").sum())
            if soma != total_esperado:
                problemas.append(f"{rel}: soma de todas as células = {soma}, esperado {total_esperado}")


def main() -> None:
    total_esperado = total_tla()
    print(f"Total de imagens no TLA (contado das pastas): {total_esperado}")

    problemas: list[str] = []
    arquivos = sorted(RESULTS_DIR.rglob("*.csv"))
    checados = 0
    for caminho in arquivos:
        rel = caminho.relative_to(RESULTS_DIR.parent).as_posix()
        try:
            cabecalho = pd.read_csv(caminho, nrows=0)
        except pd.errors.EmptyDataError:
            continue  # ex.: sobreposicao_*.csv de externo_verificar.py quando não há nenhuma sobreposição
        except Exception as e:
            problemas.append(f"{rel}: não consegui ler o cabeçalho ({e})")
            continue
        colunas = list(cabecalho.columns)

        if eh_matriz(colunas):
            df = pd.read_csv(caminho, index_col=0)
            deve_ser_completa = caminho.parent.parent.name == "experimentos"
            checar_matriz(df, rel, problemas, total_esperado, deve_ser_completa)
            checados += 1
            continue

        relevante = any(c in colunas for c in ("nome", "nome_previsto", "segunda_opcao")) or \
            "classe" in colunas
        if not relevante:
            continue
        df = pd.read_csv(caminho)
        checar_pares_nome(df, rel, problemas)
        checar_coluna_classe(df, rel, problemas, total_esperado)
        checados += 1

    print(f"Arquivos com colunas de classe/nome checados: {checados} de {len(arquivos)} CSVs em {RESULTS_DIR}")

    if problemas:
        print(f"\n{len(problemas)} problema(s) encontrado(s):")
        for p in problemas:
            print(f"  - {p}")
        sys.exit(1)

    print("\nTudo certo: nomes batem com CLASSES_CURTO, nenhuma classe faltando ou duplicada "
          "nas tabelas cheias, somas batem com o total do TLA.")


if __name__ == "__main__":
    main()
