"""C8, C9 e D2 — Treino com validação cruzada.

Treina uma arquitetura pré-treinada em cada fold da C5, em até duas fases:
  fase 1 (congelada): só a cabeça classificadora é treinada;
  fase 2 (fine-tuning, opcional): a rede inteira é treinada com learning rate menor.

C8: a função de perda usa pesos por classe ("balanced"), calculados no treino de cada fold.
Parada antecipada: pela perda na validação, restaurando o melhor estado.

Saídas em results/experimentos/<id>/:
  config.json, log_epocas.csv, metricas_folds.csv, previsoes.csv,
  por_classe.csv, matriz_confusao.csv (juntando o teste dos 5 folds), resumo.json
E uma linha nova em results/experimentos.csv (planilha de experimentos, tarefa A2).

Exemplos:
    # teste rápido (1 fold, 2 épocas) para ver se tudo roda
    python scripts/treinar.py --folds 0 --epocas-cong 2 --tag teste

    # C9 — baseline: MobileNetV2 congelada, 5 folds
    python scripts/treinar.py --arquitetura mobilenet_v2 --tag baseline

    # D2 — com fine-tuning
    python scripts/treinar.py --arquitetura mobilenet_v2 --epocas-ft 20 --tag ft

    # D10 — D9c + augmentation estilo campo + label smoothing
    python scripts/treinar.py --epocas-ft 20 --extra-unificado --aug-campo --suavizacao 0.1 \\
        --salvar-modelo --tag d10
"""
import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import RESULTS_DIR, SEED  # noqa: E402
from src.dataset import TLADataset  # noqa: E402
from src.externo import ExternoDataset, FonteUnificadaDataset  # noqa: E402
from src.metricas import N_CLASSES, calcular, matriz, por_classe  # noqa: E402
from src.modelos import (ARQUITETURAS, congelar_backbone, criar_modelo,  # noqa: E402
                         descongelar_tudo, modo_treino, n_parametros)
from src.transforms import transformacoes  # noqa: E402


def rodar_epoca(modelo, dl, perda_fn, otim=None):
    treino = otim is not None
    if treino:
        modo_treino(modelo)
    else:
        modelo.eval()
    soma, n, ys, ps = 0.0, 0, [], []
    with torch.set_grad_enabled(treino):
        for x, y in dl:
            if treino:
                otim.zero_grad()
            saida = modelo(x)
            perda = perda_fn(saida, y)
            if treino:
                perda.backward()
                otim.step()
            soma += perda.item() * len(y)
            n += len(y)
            ys += y.tolist()
            ps += saida.argmax(1).tolist()
    return soma / n, ys, ps


def treinar_fase(modelo, dl_tr, dl_val, perda_fn, lr, epocas, paciencia, fase, fold, log):
    params = [p for p in modelo.parameters() if p.requires_grad]
    otim = torch.optim.Adam(params, lr=lr)
    melhor_perda, melhor_estado, sem_melhora = math.inf, copy.deepcopy(modelo.state_dict()), 0
    for ep in range(1, epocas + 1):
        t0 = time.perf_counter()
        perda_tr, ytr, ptr = rodar_epoca(modelo, dl_tr, perda_fn, otim)
        perda_val, yv, pv = rodar_epoca(modelo, dl_val, perda_fn)
        m_tr, m_val = calcular(ytr, ptr), calcular(yv, pv)
        dur = time.perf_counter() - t0
        log.append({"fold": fold, "fase": fase, "epoca": ep, "perda_treino": perda_tr,
                    "perda_val": perda_val, "acc_treino": m_tr["acuracia"],
                    "acc_val": m_val["acuracia"], "f1_val": m_val["f1_macro"], "segundos": dur})
        print(f"  fold {fold} | {fase} | época {ep:2d} | perda treino {perda_tr:.3f} | "
              f"perda val {perda_val:.3f} | acc val {m_val['acuracia']:.3f} | "
              f"F1 val {m_val['f1_macro']:.3f} | {dur:.0f}s")
        if perda_val < melhor_perda - 1e-4:
            melhor_perda, melhor_estado, sem_melhora = perda_val, copy.deepcopy(modelo.state_dict()), 0
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                print(f"  parada antecipada (sem melhora por {paciencia} épocas)")
                break
    modelo.load_state_dict(melhor_estado)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arquitetura", choices=list(ARQUITETURAS), default="mobilenet_v2")
    ap.add_argument("--modo-split", default="kfold", choices=["kfold", "holdout"])
    ap.add_argument("--folds", type=int, nargs="*", help="folds a rodar (padrão: todos)")
    ap.add_argument("--epocas-cong", type=int, default=30)
    ap.add_argument("--epocas-ft", type=int, default=0, help="0 = sem fine-tuning")
    ap.add_argument("--lr-cong", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--sem-pesos", action="store_true", help="desliga os pesos por classe (C8)")
    ap.add_argument("--salvar-modelo", action="store_true", help="salva os pesos de cada fold")
    ap.add_argument("--tag", default="", help="rótulo livre para identificar o experimento")
    ap.add_argument("--extra", type=Path,
                     help="D9: pasta de um dataset externo (ex. data/externo/v4hx9). Suas imagens "
                          "'conhecida'+incluídas (results/nivel2/<nome>/manifesto.csv) entram no "
                          "treino de todos os folds; validação e teste continuam só com o TLA.")
    ap.add_argument("--extra-unificado", action="store_true",
                     help="D9c: usa só o conjunto 'treino' de results/splits/externo_unificado.csv "
                          "(v4hx9+h7z8y deduplicados por chave) em vez de --extra.")
    ap.add_argument("--aug-campo", action="store_true",
                     help="D10: augmentation estilo campo no treino (ver src/transforms.py)")
    ap.add_argument("--suavizacao", type=float, default=0.0,
                     help="D10: label smoothing da função de perda (0 = desligado)")
    ap.add_argument("--continuar", metavar="ID",
                     help="retoma um experimento interrompido: reaproveita os folds já salvos em "
                          "results/experimentos/<ID> e roda só os que faltam (use os mesmos argumentos)")
    args = ap.parse_args()
    if args.extra and args.extra_unificado:
        sys.exit("Use --extra ou --extra-unificado, não os dois.")

    pasta_splits = RESULTS_DIR / "splits" / args.modo_split
    arquivos = sorted(pasta_splits.glob("fold_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
    if not arquivos:
        sys.exit(f"Nenhum fold em {pasta_splits}. Rode antes: python scripts/c5_divisao.py")
    folds = args.folds if args.folds else list(range(len(arquivos)))

    modo = "congelado" if args.epocas_ft == 0 else "finetune"
    exp_id = args.continuar or (f"{datetime.now():%Y%m%d-%H%M}_{args.arquitetura}_{modo}"
                                + (f"_{args.tag}" if args.tag else ""))
    saida = RESULTS_DIR / "experimentos" / exp_id
    if args.continuar and not (saida / "metricas_folds.csv").exists():
        sys.exit(f"Nada para continuar em {saida}")
    saida.mkdir(parents=True, exist_ok=True)

    tf_treino = transformacoes(treino=True, campo=args.aug_campo)
    extra_nome = args.extra.name if args.extra else None
    ds_extra = None
    if args.extra:
        manifesto_extra = RESULTS_DIR / "nivel2" / extra_nome / "manifesto.csv"
        ds_extra = ExternoDataset(args.extra, manifesto_extra, tf_treino)
        print(f"D9: +{len(ds_extra)} imagens de '{extra_nome}' em todos os folds de treino")
    elif args.extra_unificado:
        extra_nome = "externo_unificado"
        csv_unificado = RESULTS_DIR / "splits" / "externo_unificado.csv"
        ds_extra = FonteUnificadaDataset(csv_unificado, "treino", tf_treino)
        print(f"D9c: +{len(ds_extra)} imagens de '{extra_nome}' (treino) em todos os folds")

    cfg = {**vars(args), "seed": SEED, "id": exp_id, "torch": torch.__version__}
    cfg["extra"] = str(args.extra) if args.extra else None  # Path não é serializável em JSON
    cfg["extra_treino"] = extra_nome  # nome da fonte extra (usado pelo D6 para detectar contaminação)
    log, metricas_folds, previsoes = [], [], []
    segundos_anteriores = 0.0
    if args.continuar:
        # Cada fold tem semente própria (SEED + fold), então retomar dá o mesmo resultado
        # de uma rodada contínua. O config.json original é mantido.
        log = pd.read_csv(saida / "log_epocas.csv").to_dict("records")
        metricas_folds = pd.read_csv(saida / "metricas_folds.csv").to_dict("records")
        previsoes = pd.read_csv(saida / "previsoes.csv").to_dict("records")
        prontos = {int(m["fold"]) for m in metricas_folds}
        segundos_anteriores = sum(l["segundos"] for l in log)
        folds = [f for f in folds if f not in prontos]
        print(f"Continuando {exp_id}: folds já prontos {sorted(prontos)}")
    else:
        (saida / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"Experimento: {exp_id}\nFolds: {folds}")

    t_inicio = time.perf_counter() - segundos_anteriores
    for fold in folds:
        torch.manual_seed(SEED + fold)
        csv = pasta_splits / f"fold_{fold}.csv"
        ds_tr = TLADataset(csv, "treino", tf_treino)
        ds_val = TLADataset(csv, "validacao", transformacoes(treino=False))
        ds_te = TLADataset(csv, "teste", transformacoes(treino=False))
        rotulos_tr = ds_tr.rotulos()
        ds_tr_final = ds_tr
        if ds_extra is not None:
            rotulos_tr = rotulos_tr + ds_extra.rotulos()
            ds_tr_final = ConcatDataset([ds_tr, ds_extra])
        gerador = torch.Generator().manual_seed(SEED + fold)
        dl_tr = DataLoader(ds_tr_final, batch_size=args.lote, shuffle=True, generator=gerador)
        dl_val = DataLoader(ds_val, batch_size=args.lote)
        dl_te = DataLoader(ds_te, batch_size=args.lote)

        # C8 — pesos por classe calculados com o treino deste fold (+ extra, se houver; D9)
        if args.sem_pesos:
            pesos = None
        else:
            w = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=rotulos_tr)
            pesos = torch.tensor(w, dtype=torch.float32)
        perda_fn = torch.nn.CrossEntropyLoss(weight=pesos, label_smoothing=args.suavizacao)

        modelo, cabeca = criar_modelo(args.arquitetura, N_CLASSES)
        congelar_backbone(modelo, cabeca)
        tot, trein = n_parametros(modelo)
        print(f"\n=== Fold {fold} | treino {len(ds_tr_final)} | val {len(ds_val)} | teste {len(ds_te)} | "
              f"parâmetros treináveis {trein:,} de {tot:,} ===")
        treinar_fase(modelo, dl_tr, dl_val, perda_fn, args.lr_cong, args.epocas_cong,
                     args.paciencia, "congelada", fold, log)
        if args.epocas_ft > 0:
            descongelar_tudo(modelo)
            treinar_fase(modelo, dl_tr, dl_val, perda_fn, args.lr_ft, args.epocas_ft,
                         args.paciencia, "finetune", fold, log)

        _, yte, pte = rodar_epoca(modelo, dl_te, perda_fn)
        m = calcular(yte, pte)
        metricas_folds.append({"fold": fold, **m})
        print(f"  TESTE fold {fold}: acurácia {m['acuracia']:.3f} | F1 macro {m['f1_macro']:.3f} | "
              f"acurácia balanceada {m['acuracia_balanceada']:.3f}")
        for arq, y, p in zip(ds_te.df["arquivo"], yte, pte):
            previsoes.append({"fold": fold, "arquivo": arq, "classe_real": y + 1, "classe_prevista": p + 1})
        if args.salvar_modelo:
            torch.save(modelo.state_dict(), saida / f"modelo_fold{fold}.pt")

        # salva a cada fold, para não perder nada se o treino for interrompido
        pd.DataFrame(log).to_csv(saida / "log_epocas.csv", index=False)
        pd.DataFrame(metricas_folds).to_csv(saida / "metricas_folds.csv", index=False)
        pd.DataFrame(previsoes).to_csv(saida / "previsoes.csv", index=False)

    duracao = time.perf_counter() - t_inicio
    mf = pd.DataFrame(metricas_folds)
    prev = pd.DataFrame(previsoes)
    y_all, p_all = prev["classe_real"] - 1, prev["classe_prevista"] - 1
    por_classe(y_all, p_all, CLASSES_CURTO).to_csv(saida / "por_classe.csv", index=False)
    nomes = [CLASSES_CURTO[str(i + 1)] for i in range(N_CLASSES)]
    pd.DataFrame(matriz(y_all, p_all), index=nomes, columns=nomes).to_csv(saida / "matriz_confusao.csv")

    chaves = ["acuracia", "acuracia_balanceada", "precisao_macro", "recall_macro", "f1_macro"]
    resumo = {"id": exp_id, "folds": sorted(int(f) for f in mf["fold"]), "minutos": round(duracao / 60, 1)}
    for k in chaves:
        resumo[f"{k}_media"] = round(mf[k].mean(), 4)
        resumo[f"{k}_dp"] = round(mf[k].std(ddof=1), 4) if len(mf) > 1 else 0.0
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2))

    linha = {"id": exp_id, "data": f"{datetime.now():%Y-%m-%d %H:%M}", "arquitetura": args.arquitetura,
             "modo": modo, "epocas_cong": args.epocas_cong, "epocas_ft": args.epocas_ft,
             "lr_cong": args.lr_cong, "lr_ft": args.lr_ft, "lote": args.lote,
             "pesos_classe": not args.sem_pesos, "seed": SEED, "n_folds": len(mf),
             **{k: v for k, v in resumo.items() if k.endswith(("_media", "_dp"))},
             "minutos": resumo["minutos"], "tag": args.tag, "extra_treino": extra_nome or "",
             "aug_campo": args.aug_campo, "suavizacao": args.suavizacao}
    planilha = RESULTS_DIR / "experimentos.csv"
    # Reescreve a planilha inteira (em vez de só anexar) para acomodar a coluna nova
    # extra_treino sem desalinhar as linhas de experimentos anteriores.
    antigas = pd.read_csv(planilha) if planilha.exists() else pd.DataFrame()
    pd.concat([antigas, pd.DataFrame([linha])], ignore_index=True).to_csv(planilha, index=False)

    print(f"\n=== Resultado ({len(mf)} fold(s), {resumo['minutos']} min) ===")
    for k in chaves:
        print(f"  {k:22s} {resumo[f'{k}_media']:.3f} ± {resumo[f'{k}_dp']:.3f}")
    print(f"\nArquivos em {saida}\nLinha adicionada em {planilha}")


if __name__ == "__main__":
    main()
