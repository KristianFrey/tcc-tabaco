"""D6b na fonte externa unificada — teste dos blocos com as 460 fotos de
results/splits/externo_unificado.csv (v4hx9+h7z8y deduplicadas por chave, treino+teste).

Mesmo procedimento do scripts/d6b_blocos.py — `src.externo.gerar_blocos`, grade 2x2,
sobreposição de 30%, e as duas regras fixadas de antemão:

  media:       média das probabilidades de todos os blocos da imagem
  confiante:   resposta do bloco em que o modelo teve mais certeza (softmax máximo)

— mas sobre a fonte unificada, que substituiu os resultados separados de v4hx9 e h7z8y
(ver scripts/d9c_nivel2_definitivo.py). O "sem blocos" é lido das previsões já salvas por
aquele script para o mesmo experimento; aqui só os blocos passam pela rede.

Só inferência, com os pesos salvos (modelo_fold*.pt, média dos 5 modelos). Não use com o
D9c: metade dessas fotos entrou no treino dele.

Saída em results/nivel2_blocos/externo_unificado/<experimento>/:
  previsoes.csv, comparacao.csv, resumo.json

Uso:
    python scripts/d6b_blocos_unificado.py --experimento 20260922-2107_mobilenet_v2_finetune_final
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
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.externo import gerar_blocos  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

RAIZES = {"v4hx9": DATA_DIR / "externo" / "v4hx9", "h7z8y": DATA_DIR / "externo" / "h7z8y"}


class ListaBlocosUnificada(Dataset):
    def __init__(self, df: pd.DataFrame, grade: int, sobreposicao: float):
        self.df = df.reset_index(drop=True)
        self.grade, self.sobreposicao = grade, sobreposicao
        self.transform = transformacoes(treino=False)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        linha = self.df.iloc[i]
        with Image.open(RAIZES[linha["origem"]] / linha["arquivo"]) as im:
            im.draft("RGB", (672 * self.grade, 448 * self.grade))  # igual ao d6b_blocos.py
            blocos = gerar_blocos(im.convert("RGB"), grade=self.grade, sobreposicao=self.sobreposicao)
        return torch.stack([self.transform(b) for b in blocos]), i


def carregar_modelos(pasta_exp: Path) -> list:
    cfg = json.loads((pasta_exp / "config.json").read_text())
    if cfg.get("extra_treino"):
        sys.exit(f"'{pasta_exp.name}' treinou com extra_treino='{cfg['extra_treino']}': "
                 f"a fonte unificada inteira não é teste independente para ele.")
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


def metricas_por_classe(df: pd.DataFrame, col_prevista: str) -> pd.DataFrame:
    linhas = []
    for c in sorted(df["classe"].unique()):
        reais = df[df["classe"] == c]
        previstas = df[df[col_prevista] == c]
        tp = int((reais["classe"] == reais[col_prevista]).sum())
        linhas.append({"classe": c, "nome": CLASSES_CURTO[str(c)], "n_imagens": len(reais),
                       "recall": tp / len(reais),
                       "precisao": tp / len(previstas) if len(previstas) else float("nan")})
    return pd.DataFrame(linhas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento", required=True)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--grade", type=int, default=2, help="blocos por lado (grade x grade)")
    ap.add_argument("--sobreposicao", type=float, default=0.3, help="fração de sobreposição entre blocos vizinhos")
    args = ap.parse_args()

    pasta_exp = RESULTS_DIR / "experimentos" / args.experimento
    csv_sem_blocos = (RESULTS_DIR / "nivel2" / "externo_unificado_completo" / args.experimento
                      / "previsoes.csv")
    if not csv_sem_blocos.exists():
        raise FileNotFoundError(f"{csv_sem_blocos} não existe. Rode antes o scripts/d9c_nivel2_definitivo.py.")

    df = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")  # todas as 460, treino+teste
    sem = pd.read_csv(csv_sem_blocos)
    assert (sem["chave"].values == df["chave"].values).all(), "previsões sem blocos fora de ordem"
    df["classe_prevista_sem_blocos"] = sem["classe_prevista"]
    df["confianca_sem_blocos"] = sem["confianca"]

    n_blocos = args.grade ** 2
    print(f"=== D6b — blocos na fonte unificada: {len(df)} imagens x {n_blocos} blocos "
          f"(grade {args.grade}x{args.grade}, sobreposição {args.sobreposicao:.0%}) ===")

    modelos = carregar_modelos(pasta_exp)
    dl = DataLoader(ListaBlocosUnificada(df, args.grade, args.sobreposicao), batch_size=args.lote)
    probs = np.zeros((len(df), n_blocos, N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for x, idx in tqdm(dl, desc="Classificando"):
            b, k, c, h, w = x.shape
            p = torch.stack([torch.softmax(m(x.view(b * k, c, h, w)), dim=1) for m in modelos]).mean(0)
            probs[idx.numpy()] = p.view(b, k, N_CLASSES).numpy()

    prob_media = probs.mean(axis=1)
    df["classe_prevista_media"] = prob_media.argmax(1) + 1
    df["confianca_media"] = prob_media.max(1)
    bloco_confiante = probs.max(axis=2).argmax(axis=1)
    prob_confiante = probs[np.arange(len(df)), bloco_confiante]
    df["classe_prevista_confiante"] = prob_confiante.argmax(1) + 1
    df["confianca_confiante"] = prob_confiante.max(1)

    saida = RESULTS_DIR / "nivel2_blocos" / "externo_unificado" / args.experimento
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "previsoes.csv", index=False)

    regras = ["sem_blocos", "media", "confiante"]
    pcs = {r: metricas_por_classe(df, f"classe_prevista_{r}") for r in regras}
    comp = pcs["sem_blocos"][["classe", "nome", "n_imagens"]].copy()
    for r in regras:
        comp[f"recall_{r}"] = pcs[r]["recall"].values
    for r in regras:
        comp[f"precisao_{r}"] = pcs[r]["precisao"].values
    comp.to_csv(saida / "comparacao.csv", index=False)

    resumo = {"fonte": "externo_unificado (v4hx9+h7z8y deduplicado)", "experimento": args.experimento,
              "grade": args.grade, "sobreposicao": args.sobreposicao, "n_blocos_por_imagem": n_blocos,
              "n_imagens": len(df), "classes_presentes": len(comp)}
    for r in regras:
        col = f"classe_prevista_{r}"
        resumo[r] = {
            "acuracia": round(float((df["classe"] == df[col]).mean()), 4),
            "acuracia_balanceada": round(float(pcs[r]["recall"].mean()), 4),
            "doente_classificada_saudavel": int(((df["classe"] != 16) & (df[col] == 16)).sum()),
        }
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))

    for r in regras:
        print(f"{r:11s} acurácia {resumo[r]['acuracia']:.3f} | "
              f"balanceada {resumo[r]['acuracia_balanceada']:.3f}")
    print("\nRecall por classe (sem blocos → média → confiante):")
    print(comp.round(3).to_string(index=False))
    print(f"\nArquivos em {saida}")


if __name__ == "__main__":
    main()
