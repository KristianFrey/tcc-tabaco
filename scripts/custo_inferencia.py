"""D4 — Custo computacional de cada arquitetura na inferência (uso do modelo).

Mede, na CPU desta máquina, para uma imagem do tamanho usado no projeto (224×336):
  - número de parâmetros;
  - tamanho do arquivo de pesos (MB);
  - tempo médio para classificar UMA imagem (ms), como no uso real em campo;
  - pico aproximado de memória do processo (MB), quando disponível.

O custo não depende dos pesos treinados, só da arquitetura; por isso usa as redes
com 16 classes e pesos do ImageNet.

Saída: results/tabelas/d4_custo_inferencia.csv (+ .md)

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
from src.modelos import ARQUITETURAS, criar_modelo, n_parametros  # noqa: E402
from src.transforms import TAMANHO  # noqa: E402

REPETICOES = 30
AQUECIMENTO = 5


def tamanho_mb(modelo) -> float:
    buf = io.BytesIO()
    torch.save(modelo.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def tempo_por_imagem_ms(modelo) -> float:
    x = torch.randn(1, 3, *TAMANHO)
    modelo.eval()
    with torch.no_grad():
        for _ in range(AQUECIMENTO):
            modelo(x)
        t0 = time.perf_counter()
        for _ in range(REPETICOES):
            modelo(x)
    return (time.perf_counter() - t0) / REPETICOES * 1000


def main() -> None:
    linhas = []
    for nome in ARQUITETURAS:
        print(f"Medindo {nome}...")
        modelo, _ = criar_modelo(nome, 16)
        total, _ = n_parametros(modelo)
        linhas.append({
            "arquitetura": nome,
            "parametros_milhoes": round(total / 1e6, 2),
            "arquivo_mb": round(tamanho_mb(modelo), 1),
            "ms_por_imagem_cpu": round(tempo_por_imagem_ms(modelo), 1),
        })
    df = pd.DataFrame(linhas)
    saida = RESULTS_DIR / "tabelas"
    saida.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida / "d4_custo_inferencia.csv", index=False)
    md = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    (saida / "d4_custo_inferencia.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nImagem {TAMANHO[0]}×{TAMANHO[1]}, lote 1, {torch.get_num_threads()} threads\n")
    print(df.to_string(index=False))
    print(f"\nTabela salva em {saida}")


if __name__ == "__main__":
    main()