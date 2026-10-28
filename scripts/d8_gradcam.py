"""D8 — Grad-CAM: mapas de calor mostrando onde o modelo olha.

Duas perguntas: (1) a canela-preta é reconhecida pelo sintoma ou pelo fundo de solo?
(2) nas fotos de planta inteira do Nível 2, o modelo olha para as lesões ou para
outras regiões? Análise qualitativa: nenhuma métrica é calculada sobre os mapas, e
nenhum modelo é retreinado ou reavaliado — só passes de inferência para gerar os mapas.

Seleção das imagens (sorteada com seed 42 e salva em results/gradcam/selecao.csv
antes de qualquer mapa ser gerado, para não escolher exemplos depois de ver o resultado):
  A — TLA: 1 acerto + 1 erro por classe (quando existir erro), explicados pelo modelo
      do fold em que a imagem estava no teste (previsoes.csv do experimento final).
  B — TLA: as 11 imagens de canela-preta (classe 6).
  C — externo: 2 imagens por classe presente na metade de teste da fonte unificada
      (results/splits/externo_unificado.csv), explicadas pela média dos 5 modelos do
      experimento principal e pela média dos 5 modelos do D9c, lado a lado.

Camada-alvo: a última camada convolucional (model.features[-1] na MobileNetV2).
Classe-alvo do mapa: a classe prevista (o que o modelo usou para decidir); nos erros,
o mapa da classe verdadeira também é gerado (salvo avulso), para comparação.

Saídas:
  results/gradcam/selecao.csv — lista sorteada das imagens (antes de gerar os mapas)
  results/gradcam/*.png       — mapas individuais, para usar avulsos no texto
  figures/d8_tla_acertos_erros.png
  figures/d8_canela_preta_tla.png
  figures/d8_externo_principal_vs_d9c.png

Uso:
    python scripts/d8_gradcam.py
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pytorch_grad_cam import GradCAM  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classe import CLASSES_CURTO  # noqa: E402
from src.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED, TLA_RAW_DIR  # noqa: E402
from src.externo import recortar_3x2  # noqa: E402
from src.metricas import N_CLASSES  # noqa: E402
from src.modelos import criar_modelo  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

DPI = 150  # figuras com muitas linhas: DPI mais alto deixaria o arquivo gigante
PESO_IMAGEM = 0.6  # show_cam_on_image: resultado = PESO_IMAGEM*imagem + (1-PESO_IMAGEM)*mapa (~40% de opacidade)
COR_ACERTO, COR_ERRO = "#4C7A5A", "#C0703A"  # mesma paleta das outras figuras do projeto
EXTERNO_RAIZES = {"v4hx9": DATA_DIR / "externo" / "v4hx9", "h7z8y": DATA_DIR / "externo" / "h7z8y"}
PASTA_GRADCAM = RESULTS_DIR / "gradcam"


def carregar_modelos(exp_id: str) -> dict[int, torch.nn.Module]:
    pasta = RESULTS_DIR / "experimentos" / exp_id
    cfg = json.loads((pasta / "config.json").read_text())
    pesos = sorted(pasta.glob("modelo_fold*.pt"))
    if not pesos:
        sys.exit(f"Nenhum modelo_fold*.pt em {pasta}. O experimento foi rodado com --salvar-modelo?")
    modelos = {}
    for p in pesos:
        fold = int(p.stem.replace("modelo_fold", ""))
        m, _ = criar_modelo(cfg["arquitetura"], N_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        modelos[fold] = m
    print(f"{exp_id}: {len(modelos)} modelos carregados ({cfg['arquitetura']})")
    return modelos


def preparar_imagem(caminho: Path, recortar: bool) -> tuple[np.ndarray, torch.Tensor]:
    """Abre, recorta (se externa) e redimensiona. Retorna a imagem de exibição
    (224×336×3, float em [0,1]) e o tensor normalizado de entrada do modelo (1×3×224×336)."""
    with Image.open(caminho) as im:
        img = im.convert("RGB")
    if recortar:
        img = recortar_3x2(img)
    disp = transformacoes(treino=False, normalizar=False)(img).permute(1, 2, 0).numpy()
    entrada = transformacoes(treino=False, normalizar=True)(img).unsqueeze(0)
    return disp, entrada


def prever(modelos: list[torch.nn.Module], entrada: torch.Tensor) -> tuple[int, float]:
    """Softmax médio de uma lista de modelos (1 modelo = explicação de um fold só)."""
    with torch.no_grad():
        probs = torch.stack([torch.softmax(m(entrada), dim=1)[0] for m in modelos]).mean(0)
    classe = int(probs.argmax().item()) + 1
    return classe, float(probs[classe - 1].item())


def mapa_cam(cams: list[GradCAM], entrada: torch.Tensor, classe_alvo: int) -> np.ndarray:
    """Grad-CAM médio (classe_alvo em 1..16) de uma lista de explicadores já construídos."""
    alvo = [ClassifierOutputTarget(classe_alvo - 1)]
    mapas = [cam(input_tensor=entrada, targets=alvo)[0] for cam in cams]
    return np.mean(mapas, axis=0)


def sobrepor(disp: np.ndarray, grayscale_cam: np.ndarray) -> np.ndarray:
    return show_cam_on_image(disp, grayscale_cam, use_rgb=True, image_weight=PESO_IMAGEM)


def salvar(nome: str, imagem_uint8: np.ndarray) -> None:
    PASTA_GRADCAM.mkdir(parents=True, exist_ok=True)
    Image.fromarray(imagem_uint8).save(PASTA_GRADCAM / f"{nome}.png")


def para_uint8(disp_float: np.ndarray) -> np.ndarray:
    return (disp_float * 255).round().astype(np.uint8)


def selecionar_com_fallback(pool: pd.DataFrame, k: int, rng: np.random.Generator,
                             caminho_fn) -> list[tuple[pd.Series, bool]]:
    """Sorteia até k linhas de pool (ordem embaralhada por rng) e confirma que cada
    imagem abre; se não abrir, pula para a próxima da ordem sorteada e marca a troca."""
    ordem = list(pool.index)
    rng.shuffle(ordem)
    escolhidas, pos = [], 0
    while len(escolhidas) < k and pos < len(ordem):
        tentativas = 0
        while pos < len(ordem):
            linha = pool.loc[ordem[pos]]
            pos += 1
            tentativas += 1
            try:
                with Image.open(caminho_fn(linha)) as im:
                    im.convert("RGB")
                escolhidas.append((linha, tentativas > 1))
                break
            except Exception as e:
                print(f"    !! não abriu {caminho_fn(linha)} ({e}); tentando a próxima do sorteio")
    return escolhidas


def figura_linhas(linhas: list[list[tuple[np.ndarray, str, str]]], saida: Path,
                   largura: float = 2.7, altura: float = 2.4) -> None:
    """linhas: lista de linhas, cada uma uma lista de (imagem, título, cor_titulo) —
    mesmo número de painéis em todas as linhas da figura."""
    if not linhas:
        print(f"  (nada para {saida.name}, figura não gerada)")
        return
    n_paineis = len(linhas[0])
    nlin = len(linhas)
    fig, eixos = plt.subplots(nlin, n_paineis, figsize=(largura * n_paineis, altura * nlin), squeeze=False)
    for lin, paineis in enumerate(linhas):
        for col, (img, titulo, cor) in enumerate(paineis):
            ax = eixos[lin, col]
            ax.imshow(img)
            ax.set_title(titulo, fontsize=8, color=cor)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(saida, dpi=DPI)
    plt.close(fig)
    print(f"  {saida}")


def montar_selecao(rng: np.random.Generator, exp_final: str) -> pd.DataFrame:
    prev = pd.read_csv(RESULTS_DIR / "experimentos" / exp_final / "previsoes.csv")
    unificado = pd.read_csv(RESULTS_DIR / "splits" / "externo_unificado.csv")
    teste_unificado = unificado[unificado["conjunto"] == "teste"]

    def caminho_tla(linha):
        return TLA_RAW_DIR / linha["arquivo"]

    def caminho_externo(linha):
        return EXTERNO_RAIZES[linha["origem"]] / linha["arquivo"]

    selecao = []

    # Conjunto A — 1 acerto + 1 erro por classe (quando existir erro), TLA
    idx_a = 0
    for c in range(1, N_CLASSES + 1):
        sub = prev[prev["classe_real"] == c]
        for tipo, pool in [("acerto", sub[sub["classe_prevista"] == c]),
                            ("erro", sub[sub["classe_prevista"] != c])]:
            if pool.empty:
                continue
            for linha, trocou in selecionar_com_fallback(pool, 1, rng, caminho_tla):
                idx_a += 1
                selecao.append({"id": f"A{idx_a:02d}_c{c:02d}_{tipo}", "conjunto": "A", "classe": c,
                                 "tipo": tipo, "fold": int(linha["fold"]), "origem": "tla",
                                 "arquivo": linha["arquivo"], "trocou": trocou})

    # Conjunto B — as 11 imagens de canela-preta (classe 6), TLA
    idx_b = 0
    sub = prev[prev["classe_real"] == 6].sort_values("arquivo")
    for _, linha in sub.iterrows():
        try:
            with Image.open(caminho_tla(linha)) as im:
                im.convert("RGB")
        except Exception as e:
            print(f"    !! canela-preta {linha['arquivo']} não abriu ({e}); fora do conjunto B")
            continue
        idx_b += 1
        tipo = "acerto" if linha["classe_prevista"] == 6 else "erro"
        selecao.append({"id": f"B{idx_b:02d}_c06_{tipo}", "conjunto": "B", "classe": 6, "tipo": tipo,
                         "fold": int(linha["fold"]), "origem": "tla", "arquivo": linha["arquivo"],
                         "trocou": False})

    # Conjunto C — 2 imagens por classe presente na metade de teste da fonte unificada
    idx_c = 0
    for c in sorted(teste_unificado["classe"].unique()):
        pool = teste_unificado[teste_unificado["classe"] == c]
        for linha, trocou in selecionar_com_fallback(pool, 2, rng, caminho_externo):
            idx_c += 1
            selecao.append({"id": f"C{idx_c:02d}_c{int(c):02d}", "conjunto": "C", "classe": int(c),
                             "tipo": "", "fold": None, "origem": linha["origem"],
                             "arquivo": linha["arquivo"], "chave": linha["chave"], "trocou": trocou})

    return pd.DataFrame(selecao)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experimento-final", default="20260922-2107_mobilenet_v2_finetune_final")
    ap.add_argument("--experimento-d9c", default="20260923-1725_mobilenet_v2_finetune_d9c")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)

    print("Sorteando a seleção de imagens (seed 42)...")
    sel = montar_selecao(rng, args.experimento_final)
    PASTA_GRADCAM.mkdir(parents=True, exist_ok=True)
    sel.to_csv(PASTA_GRADCAM / "selecao.csv", index=False)
    print(f"Seleção salva em {PASTA_GRADCAM / 'selecao.csv'} ({len(sel)} imagens: "
          f"{(sel['conjunto'] == 'A').sum()} em A, {(sel['conjunto'] == 'B').sum()} em B, "
          f"{(sel['conjunto'] == 'C').sum()} em C). Trocas por falha ao abrir: {int(sel['trocou'].sum())}.")

    print("\nCarregando modelos...")
    modelos_finais = carregar_modelos(args.experimento_final)
    modelos_d9c = carregar_modelos(args.experimento_d9c)
    cams_finais = {fold: GradCAM(model=m, target_layers=[m.features[-1]]) for fold, m in modelos_finais.items()}
    cams_d9c = {fold: GradCAM(model=m, target_layers=[m.features[-1]]) for fold, m in modelos_d9c.items()}
    lista_modelos_finais = list(modelos_finais.values())
    lista_cams_finais = list(cams_finais.values())
    lista_modelos_d9c = list(modelos_d9c.values())
    lista_cams_d9c = list(cams_d9c.values())

    print("\nGerando os mapas...")
    linhas_a, linhas_b, linhas_c = [], [], []
    for n, row in enumerate(sel.itertuples(), start=1):
        print(f"  [{n}/{len(sel)}] {row.id}")
        nome_real = CLASSES_CURTO[str(row.classe)]

        if row.conjunto in ("A", "B"):
            disp, entrada = preparar_imagem(TLA_RAW_DIR / row.arquivo, recortar=False)
            modelo, cam = [modelos_finais[row.fold]], [cams_finais[row.fold]]
            previsto, conf = prever(modelo, entrada)
            grayscale = mapa_cam(cam, entrada, previsto)
            overlay = sobrepor(disp, grayscale)
            salvar(f"{row.id}_original", para_uint8(disp))
            salvar(f"{row.id}_previsto", overlay)
            if previsto != row.classe:
                overlay_real = sobrepor(disp, mapa_cam(cam, entrada, row.classe))
                salvar(f"{row.id}_real", overlay_real)

            acertou = previsto == row.classe
            cor = COR_ACERTO if acertou else COR_ERRO
            marca = "[OK]" if acertou else "[ERRO]"
            painel = [(disp, f"real: {nome_real}", "black"),
                      (overlay, f"{marca} previsto: {CLASSES_CURTO[str(previsto)]} ({conf:.0%})", cor)]
            (linhas_a if row.conjunto == "A" else linhas_b).append(painel)

        else:  # Conjunto C
            disp, entrada = preparar_imagem(EXTERNO_RAIZES[row.origem] / row.arquivo, recortar=True)

            prev_p, conf_p = prever(lista_modelos_finais, entrada)
            overlay_p = sobrepor(disp, mapa_cam(lista_cams_finais, entrada, prev_p))
            prev_d, conf_d = prever(lista_modelos_d9c, entrada)
            overlay_d = sobrepor(disp, mapa_cam(lista_cams_d9c, entrada, prev_d))

            salvar(f"{row.id}_original", para_uint8(disp))
            salvar(f"{row.id}_principal", overlay_p)
            salvar(f"{row.id}_d9c", overlay_d)
            if prev_p != row.classe:
                salvar(f"{row.id}_principal_real",
                       sobrepor(disp, mapa_cam(lista_cams_finais, entrada, row.classe)))
            if prev_d != row.classe:
                salvar(f"{row.id}_d9c_real", sobrepor(disp, mapa_cam(lista_cams_d9c, entrada, row.classe)))

            cor_p = COR_ACERTO if prev_p == row.classe else COR_ERRO
            cor_d = COR_ACERTO if prev_d == row.classe else COR_ERRO
            marca_p = "[OK]" if prev_p == row.classe else "[ERRO]"
            marca_d = "[OK]" if prev_d == row.classe else "[ERRO]"
            painel = [(disp, f"real: {nome_real}", "black"),
                      (overlay_p, f"{marca_p} principal: {CLASSES_CURTO[str(prev_p)]} ({conf_p:.0%})", cor_p),
                      (overlay_d, f"{marca_d} D9c: {CLASSES_CURTO[str(prev_d)]} ({conf_d:.0%})", cor_d)]
            linhas_c.append(painel)

    print("\nMontando as figuras...")
    FIGURES_DIR.mkdir(exist_ok=True)
    figura_linhas(linhas_a, FIGURES_DIR / "d8_tla_acertos_erros.png")
    figura_linhas(linhas_b, FIGURES_DIR / "d8_canela_preta_tla.png")
    figura_linhas(linhas_c, FIGURES_DIR / "d8_externo_principal_vs_d9c.png", largura=3.0, altura=2.6)
    print(f"\nImagens individuais em {PASTA_GRADCAM}")


if __name__ == "__main__":
    main()
