"""D6b — blocos: testa se o enquadramento (planta inteira vs. folha de perto) explica
a queda de desempenho observada no Nível 2 (ver results/nivel2/<nome>/resumo.json).

Em vez de reduzir a cena inteira (planta + fundo) para o tamanho de entrada da rede,
cada imagem é dividida numa grade de blocos com a proporção 3:2 do TLA
(`src.externo.gerar_blocos`), cada bloco é classificado pelos 5 modelos do
experimento, e as respostas dos blocos de uma imagem são combinadas por duas regras
fixadas de antemão — para não escolher a regra depois de ver qual dá o melhor número:

  media:       média das probabilidades de todos os blocos da imagem
  confiante:   resposta do bloco em que o modelo teve mais certeza (softmax máximo)

Se o enquadramento for a causa principal da queda, as duas regras devem recuperar boa
parte do recall perdido em relação ao Nível 2 sem blocos. Requer que o D6
(scripts/d6_nivel2.py) já tenha rodado para o mesmo dataset e experimento.

Saída em results/nivel2_blocos/<nome>/:
  manifesto.csv, previsoes.csv, comparacao.csv,
  matriz_confusao_media.csv, matriz_confusao_confiante.csv, resumo.json

Uso:
    python scripts/d6b_blocos.py --externo data/externo/v4hx9 --experimento 20260922-2107_mobilenet_v2_finetune_final
    python scripts/d6b_blocos.py --externo data/externo/h7z8y --experimento 20260922-2107_mobilenet_v2_finetune_final --grade 3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import RESULTS_DIR  # noqa: E402
from src.externo import gerar_blocos, montar_manifesto  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


class ListaBlocos(Dataset):
    def __init__(self, raiz: Path, arquivos: list[str], grade: int, sobreposicao: float):
        self.raiz, self.arquivos = raiz, arquivos
        self.grade, self.sobreposicao = grade, sobreposicao
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.arquivos)

    def __getitem__(self, i):
        with Image.open(self.raiz / self.arquivos[i]) as im:
            im.draft("RGB", (672 * self.grade, 448 * self.grade))
            blocos = gerar_blocos(im.convert("RGB"), grade=self.grade, sobreposicao=self.sobreposicao)
        return torch.stack([self.transform(b) for b in blocos]), i


def carregar_modelos(pasta_exp: Path) -> list:
    cfg = json.loads((pasta_exp / "config.json").read_text())
    pesos = sorted(pasta_exp.glob("modelo_fold*.pt"))
    if not pesos:
        sys.exit(f"Nenhum modelo_fold*.pt em {pasta_exp}. O experimento foi rodado com --salvar-modelo?")
    modelos = []
    for p in pesos:
        m, _ = criar_modelo(cfg["arquitetura"], N_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        modelos.append(m)
    print(f"Arquitetura: {cfg['arquitetura']} | modelos carregados: {len(modelos)}")
    return modelos


def metricas_por_classe(con: pd.DataFrame, col_classe_prevista: str) -> pd.DataFrame:
    presentes = sorted(con["classe_tla"].astype(int).unique())
    linhas = []
    for c in presentes:
        reais = con[con["classe_tla"] == c]
        previstas = con[con[col_classe_prevista] == c]
        tp = int((reais["classe_tla"] == reais[col_classe_prevista]).sum())
        linhas.append({"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais),
                       "recall": tp / len(reais),
                       "precisao": tp / len(previstas) if len(previstas) else float("nan")})
    return pd.DataFrame(linhas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--externo", type=Path, required=True)
    ap.add_argument("--experimento", required=True)
    ap.add_argument("--nome", help="nome do dataset no mapeamento (padrão: nome da pasta)")
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--grade", type=int, default=2, help="blocos por lado (grade x grade); grade=1 equivale ao D6")
    ap.add_argument("--sobreposicao", type=float, default=0.3, help="fração de sobreposição entre blocos vizinhos")
    args = ap.parse_args()

    nome = args.nome or args.externo.name
    pasta_exp = RESULTS_DIR / "experimentos" / args.experimento
    pasta_nivel2 = RESULTS_DIR / "nivel2" / nome
    comparacao_nivel2 = pasta_nivel2 / "comparacao_nivel1.csv"
    if not comparacao_nivel2.exists():
        raise FileNotFoundError(
            f"{comparacao_nivel2} não existe. Rode antes o scripts/d6_nivel2.py para '{nome}'.")
    saida = RESULTS_DIR / "nivel2_blocos" / nome
    saida.mkdir(parents=True, exist_ok=True)

    # 1) Manifesto (igual ao D6)
    man = montar_manifesto(args.externo, nome, RESULTS_DIR / "externo" / nome / "duplicatas_internas.csv")
    man.to_csv(saida / "manifesto.csv", index=False)
    usar = man[man["incluir"]].reset_index(drop=True)
    n_blocos = args.grade ** 2
    print(f"\n=== D6b — blocos: {nome} ===")
    print(f"{len(usar)} imagens x {n_blocos} blocos (grade {args.grade}x{args.grade}, "
          f"sobreposição {args.sobreposicao:.0%})")

    # 2) Inferência: cada bloco de cada imagem passa pelos 5 modelos do experimento
    modelos = carregar_modelos(pasta_exp)
    dl = DataLoader(ListaBlocos(args.externo, usar["arquivo"].tolist(), args.grade, args.sobreposicao),
                     batch_size=args.lote)
    probs = np.zeros((len(usar), n_blocos, N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc="Classificando"):
            b, k, c, h, w = x.shape
            p = torch.stack([torch.softmax(m(x.view(b * k, c, h, w)), dim=1) for m in modelos]).mean(0)
            probs[idx.numpy()] = p.view(b, k, N_CLASSES).numpy()

    # 3) Combina os blocos de cada imagem pelas duas regras fixadas de antemão
    prob_media = probs.mean(axis=1)
    usar["classe_prevista_media"] = prob_media.argmax(1) + 1
    usar["confianca_media"] = prob_media.max(1)

    conf_por_bloco = probs.max(axis=2)
    bloco_confiante = conf_por_bloco.argmax(axis=1)
    prob_confiante = probs[np.arange(len(usar)), bloco_confiante]
    usar["classe_prevista_confiante"] = prob_confiante.argmax(1) + 1
    usar["confianca_confiante"] = prob_confiante.max(1)
    usar.to_csv(saida / "previsoes.csv", index=False)

    # 4) Métricas nas classes conhecidas, para as duas regras
    con = usar[usar["tipo"] == "conhecida"].copy()
    con["classe_tla"] = con["classe_tla"].astype(int)
    pc_media = metricas_por_classe(con, "classe_prevista_media")
    pc_confiante = metricas_por_classe(con, "classe_prevista_confiante")

    for regra, pc, col in [("media", pc_media, "classe_prevista_media"),
                            ("confiante", pc_confiante, "classe_prevista_confiante")]:
        mc = pd.crosstab(con["classe_tla"].map(lambda c: CLASSES_CURTO[str(c)]),
                          con[col].map(lambda c: CLASSES_CURTO[str(c)])).reindex(
            columns=[CLASSES_CURTO[str(i)] for i in range(1, 17)], fill_value=0)
        mc.to_csv(saida / f"matriz_confusao_{regra}.csv")

    # 5) Comparação: Nível 1 -> Nível 2 sem blocos -> Nível 2 com blocos (as duas regras)
    n1 = pd.read_csv(pasta_exp / "por_classe.csv")[["classe", "recall"]].rename(
        columns={"recall": "recall_nivel1"})
    n2 = pd.read_csv(comparacao_nivel2)[["classe", "recall_nivel2", "precisao"]].rename(
        columns={"recall_nivel2": "recall_sem_blocos", "precisao": "precisao_sem_blocos"})
    comp = pc_media[["classe", "nome", "n_imagens", "recall", "precisao"]].rename(
        columns={"recall": "recall_media", "precisao": "precisao_media"})
    comp = comp.merge(pc_confiante[["classe", "recall", "precisao"]].rename(
        columns={"recall": "recall_confiante", "precisao": "precisao_confiante"}), on="classe")
    comp = comp.merge(n1, on="classe", how="left").merge(n2, on="classe", how="left")
    comp = comp[["classe", "nome", "n_imagens", "recall_nivel1", "recall_sem_blocos",
                 "recall_media", "recall_confiante", "precisao_sem_blocos",
                 "precisao_media", "precisao_confiante"]]
    comp.to_csv(saida / "comparacao.csv", index=False)

    doente_media = int(((con["classe_tla"] != 16) & (con["classe_prevista_media"] == 16)).sum())
    doente_confiante = int(((con["classe_tla"] != 16) & (con["classe_prevista_confiante"] == 16)).sum())
    resumo = {
        "dataset": nome, "experimento": args.experimento,
        "grade": args.grade, "sobreposicao": args.sobreposicao, "n_blocos_por_imagem": n_blocos,
        "imagens_conhecidas": len(con), "classes_presentes": len(pc_media),
        "media": {
            "acuracia": round(float((con["classe_tla"] == con["classe_prevista_media"]).mean()), 4),
            "acuracia_balanceada": round(float(pc_media["recall"].mean()), 4),
            "doente_classificada_saudavel": doente_media,
            "confianca_media_conhecidas": round(float(con["confianca_media"].mean()), 4),
        },
        "confiante": {
            "acuracia": round(float((con["classe_tla"] == con["classe_prevista_confiante"]).mean()), 4),
            "acuracia_balanceada": round(float(pc_confiante["recall"].mean()), 4),
            "doente_classificada_saudavel": doente_confiante,
            "confianca_media_conhecidas": round(float(con["confianca_confiante"].mean()), 4),
        },
    }
    desc = usar[usar["tipo"] == "desconhecida"]
    if not desc.empty:
        resumo["imagens_desconhecidas"] = len(desc)
        resumo["media"]["confianca_media_desconhecidas"] = round(float(desc["confianca_media"].mean()), 4)
        resumo["confiante"]["confianca_media_desconhecidas"] = round(float(desc["confianca_confiante"].mean()), 4)
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    print(f"Acurácia — média: {resumo['media']['acuracia']:.3f} | "
          f"confiante: {resumo['confiante']['acuracia']:.3f}")
    print(f"Folhas doentes → saudável — média: {doente_media} | confiante: {doente_confiante}")
    print("\nRecall por classe (Nível 1 → sem blocos → média → confiante):")
    print(comp.round(3).to_string(index=False))
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
