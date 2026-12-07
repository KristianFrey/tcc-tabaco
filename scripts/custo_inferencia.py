"""Custo de cada arquitetura para classificar uma imagem (tamanho do modelo e tempo na CPU).

Mede, na CPU desta máquina, para uma imagem do tamanho usado no projeto (224×336):
  - tamanho do arquivo de pesos (MB);
  - tempo médio para classificar UMA imagem (ms), como no uso real em campo.

O custo não depende dos pesos treinados, só da arquitetura; por isso usa as redes
com 16 classes e pesos do ImageNet.

Saída: results/tabelas/custo_inferencia.csv (+ .md)

Uso:
    python scripts/custo_inferencia.py
"""
import io
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR  # noqa: E402
from src.modelos import ARQUITETURAS, criar_modelo  # noqa: E402
from src.transforms import TAMANHO  # noqa: E402

REPETICOES = 30
AQUECIMENTO = 5


def tamanho_mb(modelo) -> float:
    ## Salva os pesos na memória (sem criar arquivo) e mede o tamanho em MB
    buf = io.BytesIO()
    torch.save(modelo.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def tempo_por_imagem_ms(modelo) -> float:
    ## Uma imagem falsa (números aleatórios) do tamanho usado no projeto: 1 x 3 x 224 x 336
    x = torch.randn(1, 3, *TAMANHO)
    ## Modo de avaliação e sem gradientes, como no uso real
    modelo.eval()
    with torch.no_grad():
        ## Aquecimento: as primeiras passadas são mais lentas e não entram na conta
        for _ in range(AQUECIMENTO):
            modelo(x)
        ## Cronometra 30 passadas e tira o tempo médio de uma, em milissegundos
        t0 = time.perf_counter()
        for _ in range(REPETICOES):
            modelo(x)
    return (time.perf_counter() - t0) / REPETICOES * 1000


def main() -> None:
    linhas = []
    ## Para cada arquitetura, cria a rede com 16 saídas e pesos do ImageNet (não os treinados)
    for nome in ARQUITETURAS:
        print(f"Medindo {nome}...")
        modelo, _ = criar_modelo(nome, 16)
        ## Mede o tamanho do arquivo e o tempo por imagem
        linhas.append({
            "arquitetura": nome,
            "arquivo_mb": round(tamanho_mb(modelo), 1),
            "ms_por_imagem_cpu": round(tempo_por_imagem_ms(modelo), 1),
        })
    ## Grava a tabela (Tabela 6) em csv e md
    df = pd.DataFrame(linhas)
    saida = RESULTS_DIR / "tabelas"
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "custo_inferencia.csv", index=False)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    (saida / "custo_inferencia.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nImagem {TAMANHO[0]}×{TAMANHO[1]}, lote 1, {torch.get_num_threads()} threads\n")
    print(df.to_string(index=False))
    print(f"\nTabela salva em {saida}")


if __name__ == "__main__":
    main()