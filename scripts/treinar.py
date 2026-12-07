"""Treino com validação cruzada: uma arquitetura pré-treinada no ImageNet, nas 5 partições do TLA.

Em cada partição, o treino tem até duas fases:
  fase 1 (base congelada): só a nova camada de saída é treinada;
  fase 2 (ajuste fino, opcional): a rede inteira é treinada, com taxa de aprendizado menor.
A função de perda usa pesos por classe, calculados com o treino de cada partição. Cada fase
para quando a perda na validação deixa de cair por 5 épocas, e os pesos da melhor época são
mantidos.

Saídas em results/experimentos/<id>/:
  config.json, log_epocas.csv, metricas_folds.csv, previsoes.csv,
  por_classe.csv, matriz_confusao.csv (juntando o teste das 5 partições), resumo.json
e uma linha nova em results/experimentos.csv (planilha de experimentos).

Exemplos:
    # teste rápido (1 partição, 2 épocas) para ver se tudo roda
    python scripts/treinar.py --folds 0 --epocas-cong 2 --tag teste

    # base congelada (só a fase 1)
    python scripts/treinar.py --arquitetura mobilenet_v2 --tag baseline

    # modelo final: com ajuste fino, salvando os pesos
    python scripts/treinar.py --arquitetura mobilenet_v2 --epocas-ft 20 --salvar-modelo --tag final

    # modelo complementar: também com a metade "treino" do conjunto externo
    python scripts/treinar.py --epocas-ft 20 --com-externo --salvar-modelo --tag complementar

    # complementar com aumento de dados estilo campo e suavização de rótulos
    python scripts/treinar.py --epocas-ft 20 --com-externo --aug-campo --suavizacao 0.1 \\
        --salvar-modelo --tag complementar_aug_campo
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
from src.externo import FonteUnificadaDataset  # noqa: E402
from src.metricas import N_CLASSES, calcular, matriz, por_classe  # noqa: E402
from src.modelos import (ARQUITETURAS, congelar_backbone, criar_modelo,  # noqa: E402
                         descongelar_tudo, modo_treino)
from src.transforms import transformacoes  # noqa: E402


def rodar_epoca(modelo, dl, perda_fn, otim=None):
    ## Se o otimizador não é passado como param então não é treino
    treino = otim is not None
    if treino:
        modo_treino(modelo)
    else:
        modelo.eval()
    soma, n, ys, ps = 0.0, 0, [], []
    with torch.set_grad_enabled(treino):
        for x, y in dl:
            ## Dá o palpite
            saida = modelo(x)
            ## Calcula a perda
            perda = perda_fn(saida, y)
            if treino:
                ## Realiza ajustes do gradiente
                otim.zero_grad()
                perda.backward()
                otim.step()
            soma += perda.item() * len(y)
            ## Respostas erradas
            n += len(y)
            ## Respostas certas
            ys += y.tolist()
            ## Retorna o palpite (nota maior de cada)
            ps += saida.argmax(1).tolist()
    return soma / n, ys, ps


def treinar_fase(modelo, dl_tr, dl_val, perda_fn, lr, epocas, paciencia, fase, fold, log):
    params = [p for p in modelo.parameters() if p.requires_grad]
    ## Cria otimizador Adam só com os parâmetros treináveis
    otim = torch.optim.Adam(params, lr=lr)
    ## Cria as variáveis de menor perda, o estado a ser usado e quantas rodadas sem melhora
    melhor_perda, melhor_estado, sem_melhora = math.inf, copy.deepcopy(modelo.state_dict()), 0
    ## Percorre as épocas até parar no break da paciencia ou 30 épocas do parâmetro.
    for ep in range(1, epocas + 1):
        ## Aciona o contador
        t0 = time.perf_counter()
        ## Faz a rodada de treino
        perda_tr, ytr, ptr = rodar_epoca(modelo, dl_tr, perda_fn, otim)
        ## Faz a validação
        perda_val, yv, pv = rodar_epoca(modelo, dl_val, perda_fn)
        ## Calcula as métricas do lote: acurácia, precisão, recall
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
    ap.add_argument("--folds", type=int, nargs="*", help="partições a rodar (padrão: todas)")
    ap.add_argument("--epocas-cong", type=int, default=30)
    ap.add_argument("--epocas-ft", type=int, default=0, help="0 = sem fine-tuning")
    ap.add_argument("--lr-cong", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--sem-pesos", action="store_true", help="desliga os pesos por classe na função de perda")
    ap.add_argument("--salvar-modelo", action="store_true", help="salva os pesos de cada partição")
    ap.add_argument("--tag", default="", help="rótulo livre para identificar o experimento")
    ap.add_argument("--com-externo", action="store_true",
                    help="modelo complementar: acrescenta ao treino de cada partição a metade "
                         "'treino' do conjunto externo (results/splits/externo_unificado.csv)")
    ap.add_argument("--aug-campo", action="store_true",
                    help="aumento de dados estilo campo no treino (ver src/transforms.py)")
    ap.add_argument("--suavizacao", type=float, default=0.0,
                    help="suavização de rótulos (label smoothing) na função de perda; 0 = desligada")
    args = ap.parse_args()

    pasta_splits = RESULTS_DIR / "splits" / "kfold"
    arquivos = sorted(pasta_splits.glob("fold_*.csv"), key=lambda p: int(p.stem.split("_")[1]))
    if not arquivos:
        sys.exit(f"Nenhuma partição em {pasta_splits}. Rode antes: python scripts/tla_dividir_particoes.py")
    folds = args.folds if args.folds else list(range(len(arquivos)))

    ##  Cria o nome do experimento e pasta
    modo = "congelado" if args.epocas_ft == 0 else "finetune"
    exp_id = (f"{datetime.now():%Y%m%d-%H%M}_{args.arquitetura}_{modo}"
              + (f"_{args.tag}" if args.tag else ""))
    saida = RESULTS_DIR / "experimentos" / exp_id
    saida.mkdir(parents=True, exist_ok=True)

    extra_nome, ds_extra = None, None
    if args.com_externo:
        extra_nome = "externo_unificado"
        csv_unificado = RESULTS_DIR / "splits" / "externo_unificado.csv"
        ds_extra = FonteUnificadaDataset(csv_unificado, "treino",
                                         transformacoes(treino=True, campo=args.aug_campo))
        print(f"+{len(ds_extra)} imagens externas no treino de cada partição")

    cfg = {**vars(args), "seed": SEED, "id": exp_id, "torch": torch.__version__}
    cfg["extra_treino"] = extra_nome  # a avaliação externa usa isto para avisar quando o teste não é independente
    log, metricas_folds, previsoes = [], [], []
    ## Grava as configurações do treino
    (saida / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"Experimento: {exp_id}\nPartições: {folds}")

    t_inicio = time.perf_counter()
    for fold in folds:
        torch.manual_seed(SEED + fold)
        csv = pasta_splits / f"fold_{fold}.csv"
        ### Pega o csv gerado na estratificação e separa os conjuntos de treino, validação e teste
        ds_tr = TLADataset(csv, "treino", transformacoes(treino=True, campo=args.aug_campo))
        ## Validação não sofre transformação  para aumento de dados, apenas preparação
        ds_val = TLADataset(csv, "validacao", transformacoes(treino=False))
        ## Teste não sofre transformação para aumento de dados, apenas preparação
        ds_te = TLADataset(csv, "teste", transformacoes(treino=False))
        rotulos_tr = ds_tr.rotulos()
        ds_tr_final = ds_tr
        if ds_extra is not None:
            rotulos_tr = rotulos_tr + ds_extra.rotulos()
            ds_tr_final = ConcatDataset([ds_tr, ds_extra])
        gerador = torch.Generator().manual_seed(SEED + fold)
        ## Separa em lote
        dl_tr = DataLoader(ds_tr_final, batch_size=args.lote, shuffle=True, generator=gerador)
        dl_val = DataLoader(ds_val, batch_size=args.lote)
        dl_te = DataLoader(ds_te, batch_size=args.lote)

        # pesos por classe calculados com o treino desta partição (com as imagens externas, se houver)
        if args.sem_pesos:
            pesos = None
        else:
            ## Calcula o peso da classe e faz o balanceamento
            w = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=rotulos_tr)
            ## Transforma esse peso em tensor
            pesos = torch.tensor(w, dtype=torch.float32)    
        ## Pré-calcula quanto um erro pode custar
        perda_fn = torch.nn.CrossEntropyLoss(weight=pesos, label_smoothing=args.suavizacao)

        modelo, cabeca = criar_modelo(args.arquitetura, N_CLASSES)
        ## Congela a rede menos a cabeça
        congelar_backbone(modelo, cabeca)
        print(f"\n=== Partição {fold} | treino {len(ds_tr_final)} | val {len(ds_val)} | teste {len(ds_te)} ===")
        
        ## Fase 1: treino com base congelada
        treinar_fase(modelo, dl_tr, dl_val, perda_fn, args.lr_cong, args.epocas_cong,
                     args.paciencia, "congelada", fold, log)
        if args.epocas_ft > 0:
            ## Descongela toda a rede
            descongelar_tudo(modelo)
            ## Treina o modelo agora com a rede descongelada e com a taxa de aprendizado menor
            treinar_fase(modelo, dl_tr, dl_val, perda_fn, args.lr_ft, args.epocas_ft,
                         args.paciencia, "finetune", fold, log)

        ## Depois dos fins dos treinos, ele roda uma epóca para o conjunto de teste, para tirar as métricas
        _, yte, pte = rodar_epoca(modelo, dl_te, perda_fn)
        m = calcular(yte, pte)
        ## Guarda a nota da partição
        metricas_folds.append({"fold": fold, **m})
        print(f"  TESTE partição {fold}: acurácia {m['acuracia']:.3f} | F1 macro {m['f1_macro']:.3f} | "
              f"acurácia balanceada {m['acuracia_balanceada']:.3f}")
        for arq, y, p in zip(ds_te.df["arquivo"], yte, pte):
            previsoes.append({"fold": fold, "arquivo": arq, "classe_real": y + 1, "classe_prevista": p + 1})
        if args.salvar_modelo:
            torch.save(modelo.state_dict(), saida / f"modelo_fold{fold}.pt")

        # Salva a cada partição
        pd.DataFrame(log).to_csv(saida / "log_epocas.csv", index=False)
        pd.DataFrame(metricas_folds).to_csv(saida / "metricas_folds.csv", index=False)
        pd.DataFrame(previsoes).to_csv(saida / "previsoes.csv", index=False)

    duracao = time.perf_counter() - t_inicio
    ## Salva as metrica das partições numa tabela
    mf = pd.DataFrame(metricas_folds)
    prev = pd.DataFrame(previsoes)
    ## Transforma em matriz pela media das partições
    y_all, p_all = prev["classe_real"] - 1, prev["classe_prevista"] - 1
    por_classe(y_all, p_all, CLASSES_CURTO).to_csv(saida / "por_classe.csv", index=False)
    nomes = [CLASSES_CURTO[str(i + 1)] for i in range(N_CLASSES)]
    pd.DataFrame(matriz(y_all, p_all), index=nomes, columns=nomes).to_csv(saida / "matriz_confusao.csv")

    chaves = ["acuracia", "acuracia_balanceada", "precisao_macro", "recall_macro", "f1_macro"]
    resumo = {"id": exp_id, "folds": sorted(int(f) for f in mf["fold"]), "minutos": round(duracao / 60, 1)}
    
    ## Calcula a média e o desvio padrão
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
    antigas = pd.read_csv(planilha) if planilha.exists() else pd.DataFrame()
    pd.concat([antigas, pd.DataFrame([linha])], ignore_index=True).to_csv(planilha, index=False)

    print(f"\n=== Resultado ({len(mf)} partição(ões), {resumo['minutos']} min) ===")
    for k in chaves:
        print(f"  {k:22s} {resumo[f'{k}_media']:.3f} ± {resumo[f'{k}_dp']:.3f}")
    print(f"\nArquivos em {saida}\nLinha adicionada em {planilha}")


if __name__ == "__main__":
    main()
