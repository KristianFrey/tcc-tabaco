"""Confere o ambiente e estima o tempo de treino na CPU.

Mede, com a MobileNetV2 pré-treinada e a partição 0:
  1. o tempo de uma passada completa (só forward) pelo treino, que dá o custo da fase
     com a base congelada;
  2. o tempo de alguns lotes com forward + backward na rede inteira, que dá o custo
     estimado de uma época de ajuste fino.

Uso:
    python scripts/teste_ambiente.py
"""
import platform
import sys
import time
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR  # noqa: E402
from src.dataset import TLADataset  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

LOTE = 16
LOTES_FINETUNE = 5


def main() -> None:
    print("=== Ambiente ===")
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
    print(f"CPU: {platform.processor() or platform.machine()} | threads: {torch.get_num_threads()}")
    print(f"GPU CUDA disponível: {torch.cuda.is_available()}")

    fold = RESULTS_DIR / "splits" / "kfold" / "fold_0.csv"
    if not fold.exists():
        sys.exit(f"Não encontrei {fold}. Rode antes: python scripts/tla_dividir_particoes.py")

    ds = TLADataset(fold, "treino", transformacoes(treino=True))
    dl = DataLoader(ds, batch_size=LOTE, shuffle=True, num_workers=0)
    print(f"\nImagens de treino na partição 0: {len(ds)} | lotes de {LOTE}")

    print("Carregando MobileNetV2 pré-treinada (baixa os pesos na primeira vez)...")
    modelo = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    modelo.classifier[1] = torch.nn.Linear(modelo.last_channel, 16)

    # 1) Só forward, rede congelada
    modelo.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, _ in dl:
            modelo(x)
    t_forward = time.perf_counter() - t0
    print(f"\n[1] Passada completa só forward: {t_forward:.1f} s")

    # 2) Forward + backward na rede inteira
    modelo.train()
    otim = torch.optim.Adam(modelo.parameters(), lr=1e-4)
    perda = torch.nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(dl):
        if i == LOTES_FINETUNE:
            break
        otim.zero_grad()
        perda(modelo(x), y).backward()
        otim.step()
    t_lote = (time.perf_counter() - t0) / LOTES_FINETUNE
    t_epoca = t_lote * len(dl)
    print(f"[2] Ajuste fino: {t_lote:.2f} s por lote → cerca de {t_epoca / 60:.1f} min por época")

    print("\nEstimativas (MobileNetV2, 5 partições):")
    print(f"  Base congelada, 30 épocas: ~{t_forward * 30 * 5 / 3600:.1f} h")
    print(f"  Ajuste fino, 20 épocas: ~{t_epoca * 20 * 5 / 3600:.1f} h")


if __name__ == "__main__":
    main()
