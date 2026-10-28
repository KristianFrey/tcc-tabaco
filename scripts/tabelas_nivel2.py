"""Tabelas do Nível 2 (D6, D6b e D9c) em results/tabelas/, com os nomes de src/classe.py.

Não roda nenhum modelo: só lê resultados já salvos.

D6 — modelo principal na fonte externa unificada (460 fotos, 7 classes), lido de
  results/nivel2/externo_unificado_completo/<principal>/previsoes.csv   (sem blocos)
  results/nivel2_blocos/externo_unificado/<principal>/previsoes.csv     (blocos, D6b)
  gera d6_nivel2_por_classe, d6_nivel2_classes_previstas e d6_nivel2_resumo (.csv e .md)

D9c — refaz, a partir das fontes, as duas tabelas que já existiam (os números têm de
  continuar iguais; só os nomes vêm de src/classe.py):
  d9c_comparacao_por_classe_com_n.csv  (results/nivel2/externo_unificado/por_classe_*.csv)
  d9c_contagem_chaves.csv              (manifestos v4hx9/h7z8y + externo_unificado.csv)

Também imprime o F1 macro do D9c no TLA com as previsões das 5 partições reunidas.

Uso:
    python scripts/tabelas_nivel2.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from d9c_unificar import extrair_chave  # noqa: E402
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.externo import montar_manifesto  # noqa: E402
from src.metricas import calcular  # noqa: E402

PRINCIPAL = "20260922-2107_mobilenet_v2_finetune_final"
D9C = "20260923-1725_mobilenet_v2_finetune_d9c"
VIRUS = {7, 8, 9, 10}  # mosaico-do-fumo, mosaico-do-pepino, faixa-das-nervuras, vira-cabeça
SAUDAVEL = 16
N_BAIXO = 10  # abaixo disso, a classe recebe aviso de n baixo na tabela da D9c
TABELAS = RESULTS_DIR / "tabelas"


def virgula(x: float, casas: int = 2) -> str:
    return "—" if pd.isna(x) else f"{x:.{casas}f}".replace(".", ",")


def pct(n: int, total: int) -> str:
    return f"{virgula(100 * n / total, 1)}%"


def markdown(df: pd.DataFrame, formatos: dict) -> str:
    linhas = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        linhas.append("| " + " | ".join(formatos.get(c, str)(r[c]) for c in df.columns) + " |")
    return "\n".join(linhas) + "\n"


def salvar(df: pd.DataFrame, nome: str, formatos: dict | None = None) -> None:
    df.to_csv(TABELAS / f"{nome}.csv", index=False)
    if formatos is not None:
        (TABELAS / f"{nome}.md").write_text(markdown(df, formatos), encoding="utf-8")


def tabelas_d6(principal: str) -> None:
    sem = pd.read_csv(RESULTS_DIR / "nivel2" / "externo_unificado_completo" / principal / "previsoes.csv")
    blo = pd.read_csv(RESULTS_DIR / "nivel2_blocos" / "externo_unificado" / principal / "previsoes.csv")
    assert (sem["chave"].values == blo["chave"].values).all()
    assert (sem["classe_prevista"].values == blo["classe_prevista_sem_blocos"].values).all()
    df = blo
    regras = {"sem_blocos": "Sem blocos", "media": "Blocos: média", "confiante": "Blocos: mais confiante"}

    # Por classe real (as 7 presentes)
    linhas = []
    for c in sorted(df["classe"].unique()):
        reais = df[df["classe"] == c]
        linha = {"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais)}
        for r in regras:
            col = f"classe_prevista_{r}"
            prev = df[df[col] == c]
            tp = int((reais[col] == c).sum())
            linha[f"recall_{r}"] = tp / len(reais)
            linha[f"precisao_{r}"] = tp / len(prev) if len(prev) else np.nan
        linhas.append(linha)
    pc = pd.DataFrame(linhas)
    f2 = {c: virgula for c in pc.columns if c.startswith(("recall", "precisao"))}
    salvar(pc, "d6_nivel2_por_classe", f2)

    # Para onde foram as previsões (todas as 16 classes, inclusive as ausentes no externo)
    prev = pd.DataFrame({"classe": range(1, 17)})
    prev["nome"] = prev["classe"].map(lambda c: CLASSES_CURTO[str(c)])
    prev["presente_no_externo"] = prev["classe"].isin(df["classe"].unique())
    for r in regras:
        cont = df[f"classe_prevista_{r}"].value_counts()
        prev[f"n_previstas_{r}"] = prev["classe"].map(cont).fillna(0).astype(int)
    salvar(prev, "d6_nivel2_classes_previstas", {"presente_no_externo": lambda b: "sim" if b else "não"})

    # Resumo: acurácias e as contagens de grupo (doente/virose/saudável)
    doentes, viroses = df[df["classe"] != SAUDAVEL], df[df["classe"].isin(VIRUS)]
    saud = df[df["classe"] == SAUDAVEL]
    linhas = []
    for r, rotulo in regras.items():
        col = f"classe_prevista_{r}"
        d_ok = int((doentes[col] != SAUDAVEL).sum())
        v_ok = int(viroses[col].isin(VIRUS).sum())
        s_err = int((saud[col] != SAUDAVEL).sum())
        linhas.append({
            "regra": rotulo, "n_imagens": len(df),
            "acuracia": float((df["classe"] == df[col]).mean()),
            "acuracia_balanceada": float(pc[f"recall_{r}"].mean()),
            "doentes_previstas_doenca": d_ok, "n_doentes": len(doentes),
            "viroses_previstas_virose": v_ok, "n_viroses": len(viroses),
            "saudaveis_previstas_doentes": s_err, "n_saudaveis": len(saud),
            "previstas_vira_cabeca": int((df[col] == 10).sum()),
        })
    resumo = pd.DataFrame(linhas)
    salvar(resumo, "d6_nivel2_resumo", {"acuracia": lambda x: virgula(x, 3),
                                         "acuracia_balanceada": lambda x: virgula(x, 3)})

    s = resumo.iloc[0]
    print(f"=== D6 — modelo principal na fonte unificada ({len(df)} fotos, {len(pc)} classes) ===")
    print(f"Doentes previstas como alguma doença: {s.doentes_previstas_doenca}/{s.n_doentes} "
          f"({pct(s.doentes_previstas_doenca, s.n_doentes)})")
    print(f"Viroses previstas como alguma virose: {s.viroses_previstas_virose}/{s.n_viroses} "
          f"({pct(s.viroses_previstas_virose, s.n_viroses)})")
    print(f"Saudáveis previstas como doentes: {s.saudaveis_previstas_doentes}/{s.n_saudaveis} "
          f"{saud['classe_prevista_sem_blocos'].map(lambda c: CLASSES_CURTO[str(c)]).value_counts().to_dict()}")
    print("\nClasses previstas (sem blocos):")
    for r in prev.itertuples():
        marca = "" if r.presente_no_externo else "  (ausente no externo)"
        print(f"  {r.nome:22s} {r.n_previstas_sem_blocos:4d}  {pct(r.n_previstas_sem_blocos, len(df)):>6s}{marca}")
    print("\nViroses reais → classe prevista (sem blocos):",
          viroses["classe_prevista_sem_blocos"].map(lambda c: CLASSES_CURTO[str(c)]).value_counts().to_dict())
    print("\nBlocos (grade 2x2, sobreposição 30%):")
    for r in resumo.itertuples():
        print(f"  {r.regra:24s} acurácia {virgula(r.acuracia, 3)} | balanceada {virgula(r.acuracia_balanceada, 3)}")


def conferir_e_salvar(novo: pd.DataFrame, nome: str) -> None:
    """Regrava uma tabela que já existia, conferindo que os números não mudaram."""
    caminho = TABELAS / f"{nome}.csv"
    if caminho.exists():
        antigo = pd.read_csv(caminho)
        num = [c for c in novo.columns if c != "nome"]
        assert list(antigo.columns) == list(novo.columns), f"{nome}: colunas mudaram"
        pd.testing.assert_frame_equal(antigo[num].reset_index(drop=True), novo[num].reset_index(drop=True),
                                      check_dtype=False, check_exact=False, rtol=1e-9)
        trocados = (antigo["nome"] != novo["nome"]).sum()
        print(f"{nome}.csv: números conferem; {trocados} nome(s) atualizado(s)")
    salvar(novo, nome)


def tabelas_d9c() -> None:
    pasta = RESULTS_DIR / "nivel2" / "externo_unificado"
    atual = pd.read_csv(pasta / "por_classe_atual.csv")
    d9c = pd.read_csv(pasta / "por_classe_d9c.csv")
    comp = atual[["classe", "n_imagens", "recall", "precisao"]].rename(
        columns={"recall": "recall_atual", "precisao": "precisao_atual"})
    comp = comp.merge(d9c[["classe", "recall", "precisao"]].rename(
        columns={"recall": "recall_d9c", "precisao": "precisao_d9c"}), on="classe")
    comp.insert(1, "nome", comp["classe"].map(lambda c: CLASSES_CURTO[str(c)]))
    comp.insert(3, "aviso_n_baixo", comp["n_imagens"] < N_BAIXO)
    print("\n=== D9c ===")
    conferir_e_salvar(comp, "d9c_comparacao_por_classe_com_n")

    chaves = {}
    for origem in ["v4hx9", "h7z8y"]:
        man = montar_manifesto(DATA_DIR / "externo" / origem, origem,
                               RESULTS_DIR / "externo" / origem / "duplicatas_internas.csv")
        con = man[(man["tipo"] == "conhecida") & man["incluir"]].copy()
        con["chave"] = [extrair_chave(origem, a) for a in con["arquivo"]]
        chaves[origem] = con.groupby(con["classe_tla"].astype(int))["chave"].nunique()
    uni = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")
    cont = pd.DataFrame({"classe": sorted(uni["classe"].unique())})
    cont["nome"] = cont["classe"].map(lambda c: CLASSES_CURTO[str(c)])
    cont["chaves_v4hx9"] = cont["classe"].map(chaves["v4hx9"]).fillna(0).astype(int)
    cont["chaves_h7z8y"] = cont["classe"].map(chaves["h7z8y"]).fillna(0).astype(int)
    por = uni.groupby(["classe", "conjunto"])["chave"].nunique().unstack(fill_value=0)
    cont["chaves_unificado"] = cont["classe"].map(uni.groupby("classe")["chave"].nunique())
    cont["chaves_treino"] = cont["classe"].map(por["treino"])
    cont["chaves_teste"] = cont["classe"].map(por["teste"])
    cont["soma_v4_h7"] = cont["chaves_v4hx9"] + cont["chaves_h7z8y"]
    cont["sobreposicao_estimada"] = cont["soma_v4_h7"] - cont["chaves_unificado"]
    conferir_e_salvar(cont, "d9c_contagem_chaves")


def f1_tla(principal: str, d9c: str) -> None:
    print("\n=== Nível 1 (TLA), previsões das 5 partições reunidas (696) ===")
    for rotulo, exp in [("Principal", principal), ("D9c", d9c)]:
        p = pd.read_csv(RESULTS_DIR / "experimentos" / exp / "previsoes.csv")
        assert len(p) == 696 and p["arquivo"].is_unique
        m = calcular(p["classe_real"] - 1, p["classe_prevista"] - 1)
        mf = pd.read_csv(RESULTS_DIR / "experimentos" / exp / "metricas_folds.csv")
        print(f"  {rotulo:9s} F1 macro {m['f1_macro']:.4f} | acurácia {m['acuracia']:.4f} | "
              f"balanceada {m['acuracia_balanceada']:.4f}   (média das partições: F1 {mf['f1_macro'].mean():.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principal", default=PRINCIPAL)
    ap.add_argument("--d9c", default=D9C)
    args = ap.parse_args()
    tabelas_d6(args.principal)
    tabelas_d9c()
    f1_tla(args.principal, args.d9c)
    print(f"\nTabelas em {TABELAS}")


if __name__ == "__main__":
    main()
