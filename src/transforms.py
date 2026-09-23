"""C6 e C7 — Pré-processamento e data augmentation.

Decisões:
- Tamanho 224×336 (altura × largura): mantém a proporção 3:2 das imagens do TLA
  (384×256), sem distorcer nem recortar. As redes com pooling global (MobileNet,
  EfficientNet, ResNet) aceitam entradas não quadradas.
- Normalização com média e desvio do ImageNet, base do pré-treino das redes.
- Augmentation só no treino: espelhamento, rotação leve, zoom leve, brilho e contraste.
  Matiz (hue) e saturação NÃO são alterados, porque a cor faz parte do sintoma
  (amarelecimento, manchas marrons, mosaico).
"""
from torchvision import transforms

TAMANHO = (224, 336)  # (altura, largura)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]


def transformacoes(treino: bool, normalizar: bool = True) -> transforms.Compose:
    etapas = [transforms.Resize(TAMANHO)]
    if treino:
        etapas += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(degrees=15, scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    etapas.append(transforms.ToTensor())
    if normalizar:
        etapas.append(transforms.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET))
    return transforms.Compose(etapas)
