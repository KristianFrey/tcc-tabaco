"""D6 — Nível 2: teste do modelo final em um dataset externo.

1. Monta o manifesto (quais imagens entram e por quê), usando o resultado da C10.
2. Classifica as imagens com os 5 modelos do experimento final e usa a média das
   probabilidades (uma previsão por imagem).
3. Calcula as métricas nas classes com correspondência no TLA e compara o recall
   de cada classe com o do Nível 1.
4. Guarda as previsões das classes desconhecidas para a análise D10.

As imagens externas recebem recorte central para 3:2 (proporção das imagens de treino)
antes do mesmo pré-processamento de validação usado no treino.

Saída:
  results/nivel2/<nome>/manifesto.csv — um só por dataset, não depende do experimento
  results/nivel2/<nome>/<experimento>/previsoes.csv, por_classe.csv, comparacao_nivel1.csv,
    matriz_confusao.csv, resumo.json — um por experimento, para poder comparar vários
    modelos no mesmo dataset externo sem um sobrescrever o outro (D9)

Se o config.json do experimento tiver "extra_treino" igual a <nome>, esse dataset entrou
no treino do modelo — o resultado aqui não é um teste independente, e um aviso é impresso.

Uso:
    python scripts/d6_nivel2.py --externo data/externo/v4hx9 --experimento 20260922-2107_mobilenet_v2_finetune_final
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
from src.externo import montar_manifesto, recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402


class ListaImagens(Dataset):
    def __init__(self, raiz: Path, arquivos: list[str]):
        self.raiz, self.arquivos = raiz, arquivos
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.arquivos)

    def __getitem__(self, i):
        with Image.open(self.raiz / self.arquivos[i]) as im:
            im.draft("RGB", (672, 448))  # decodifica JPEGs grandes já reduzidos (mais rápido)
            img = recortar_3x2(im.convert("RGB"))
        return self.transform(img), i


def carregar_modelos(pasta_exp: Path) -> tuple[list, dict]:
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
    return modelos, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--externo", type=Path, required=True)
    ap.add_argument("--experimento", required=True)
    ap.add_argument("--nome", help="nome do dataset no mapeamento (padrão: nome da pasta)")
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    nome = args.nome or args.externo.name
    pasta_exp = RESULTS_DIR / "experimentos" / args.experimento
    pasta_dataset = RESULTS_DIR / "nivel2" / nome
    saida = pasta_dataset / args.experimento
    pasta_dataset.mkdir(parents=True, exist_ok=True)
    saida.mkdir(parents=True, exist_ok=True)

    # 1) Manifesto (um só por dataset, reaproveitado por qualquer experimento)
    man = montar_manifesto(args.externo, nome, RESULTS_DIR / "externo" / nome / "duplicatas_internas.csv")
    man.to_csv(pasta_dataset / "manifesto.csv", index=False)
    print(f"\n=== Manifesto {nome}: {len(man)} imagens ===")
    print(man.groupby(["tipo", "incluir"]).size().to_string())
    usar = man[man["incluir"]].reset_index(drop=True)

    # 2) Inferência com a média dos 5 modelos
    modelos, cfg = carregar_modelos(pasta_exp)
    if cfg.get("extra_treino") == nome:
        print(f"\n*** AVISO: este experimento treinou com '{nome}' (--extra). "
              f"O resultado abaixo NÃO é um teste independente. ***")
    dl = DataLoader(ListaImagens(args.externo, usar["arquivo"].tolist()), batch_size=args.lote)
    probs = np.zeros((len(usar), N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc="Classificando"):
            p = torch.stack([torch.softmax(m(x), dim=1) for m in modelos]).mean(0)
            probs[idx.numpy()] = p.numpy()
    usar["classe_prevista"] = probs.argmax(1) + 1
    usar["confianca"] = probs.max(1)
    usar["nome_previsto"] = usar["classe_prevista"].astype(str).map(CLASSES_CURTO)
    top2 = np.argsort(-probs, axis=1)[:, 1] + 1
    usar["segunda_opcao"] = pd.Series(top2).astype(str).map(CLASSES_CURTO)
    usar.to_csv(saida / "previsoes.csv", index=False)

    # 3) Métricas nas classes conhecidas
    con = usar[usar["tipo"] == "conhecida"].copy()
    con["acerto"] = con["classe_tla"].astype(int) == con["classe_prevista"]
    presentes = sorted(con["classe_tla"].astype(int).unique())
    linhas = []
    for c in presentes:
        reais = con[con["classe_tla"] == c]
        previstas = con[con["classe_prevista"] == c]
        tp = int(reais["acerto"].sum())
        linhas.append({"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais),
                       "recall": tp / len(reais),
                       "precisao": tp / len(previstas) if len(previstas) else float("nan")})
    pc = pd.DataFrame(linhas)
    pc.to_csv(saida / "por_classe.csv", index=False)

    mc = pd.crosstab(con["classe_tla"].astype(int).map(lambda c: CLASSES_CURTO[str(c)]),
                     con["nome_previsto"]).reindex(columns=[CLASSES_CURTO[str(i)] for i in range(1, 17)],
                                                   fill_value=0)
    mc.to_csv(saida / "matriz_confusao.csv")

    n1 = pd.read_csv(pasta_exp / "por_classe.csv")[["classe", "recall"]].rename(columns={"recall": "recall_nivel1"})
    comp = pc.merge(n1, on="classe", how="left").rename(columns={"recall": "recall_nivel2"})
    comp["diferenca"] = comp["recall_nivel2"] - comp["recall_nivel1"]
    comp = comp[["classe", "nome", "n_imagens", "recall_nivel1", "recall_nivel2", "diferenca", "precisao"]]
    comp.to_csv(saida / "comparacao_nivel1.csv", index=False)

    doente_saudavel = int(((con["classe_tla"] != 16) & (con["classe_prevista"] == 16)).sum())
    resumo = {
        "dataset": nome, "experimento": args.experimento,
        "imagens_conhecidas": len(con), "classes_presentes": len(presentes),
        "acuracia": round(float(con["acerto"].mean()), 4),
        "acuracia_balanceada": round(float(pc["recall"].mean()), 4),
        "doente_classificada_saudavel": doente_saudavel,
        "confianca_media_conhecidas": round(float(con["confianca"].mean()), 4),
    }
    desc = usar[usar["tipo"] == "desconhecida"]
    if not desc.empty:
        resumo["imagens_desconhecidas"] = len(desc)
        resumo["confianca_media_desconhecidas"] = round(float(desc["confianca"].mean()), 4)
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    print(f"\n=== Nível 2 — {nome} ===")
    print(f"Imagens avaliadas: {len(con)} em {len(presentes)} classes")
    print(f"Acurácia: {resumo['acuracia']:.3f} | acurácia balanceada: {resumo['acuracia_balanceada']:.3f}")
    print(f"Folhas doentes classificadas como saudáveis: {doente_saudavel}")
    print("\nRecall por classe (Nível 1 → Nível 2):")
    print(comp.round(3).to_string(index=False))
    if not desc.empty:
        print(f"\nConfiança média — conhecidas: {resumo['confianca_media_conhecidas']:.3f} | "
              f"desconhecidas: {resumo['confianca_media_desconhecidas']:.3f}")
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
