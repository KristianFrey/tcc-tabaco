"""Pré-processamento e aumento de dados (data augmentation).

Decisões:
- Tamanho 224×336 (altura × largura): mantém a proporção 3:2 das imagens do TLA
  (384×256), sem distorcer nem recortar. As redes com pooling global (MobileNet,
  EfficientNet, ResNet) aceitam entradas não quadradas.
- Normalização com média e desvio do ImageNet, base do pré-treino das redes.
- Augmentation só no treino: espelhamento, rotação leve, zoom leve, brilho e contraste.
  Matiz (hue) e saturação NÃO são alterados, porque a cor faz parte do sintoma
  (amarelecimento, manchas marrons, mosaico).

Aumento "estilo campo" (campo=True, só no treino): aproxima as fotos do TLA das fotos de
lavoura, para que o estilo da foto deixe de indicar a classe (no modelo complementar, só as
classes presentes no conjunto externo tinham fotos com cara de campo). Zoom mais amplo, brilho e
contraste mais fortes, desfoque e compressão JPEG. Matiz e saturação continuam intactos.
"""
from torchvision import transforms
from torchvision.transforms import v2

TAMANHO = (224, 336)  # (altura, largura)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]


def transformacoes(treino: bool, normalizar: bool = True, campo: bool = False) -> transforms.Compose:
    """Redimensiona, aplica a augmentation se treino=True (estilo campo se campo=True) e normaliza."""
    etapas = [transforms.Resize(TAMANHO)]
    if treino and campo:
        etapas += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(degrees=15, scale=(0.7, 1.1)),
            transforms.ColorJitter(brightness=0.35, contrast=0.35),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
            transforms.RandomApply([v2.JPEG(quality=(30, 90))], p=0.5),
        ]
    ## Aumento de dados
    elif treino:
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
