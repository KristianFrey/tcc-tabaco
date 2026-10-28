"""Criação das arquiteturas pré-treinadas e controle de congelamento."""
import torch.nn as nn
from torchvision import models

ARQUITETURAS = {
    "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}


def criar_modelo(nome: str, n_classes: int = 16):
    """Carrega a rede com pesos do ImageNet e troca a última camada por uma de n_classes.

    Retorna (modelo, cabeca), onde cabeca é o módulo classificador final.
    """
    construtor, pesos = ARQUITETURAS[nome]
    modelo = construtor(weights=pesos)
    if nome.startswith("resnet"):
        modelo.fc = nn.Linear(modelo.fc.in_features, n_classes)
        cabeca = modelo.fc
    else:  # MobileNet e EfficientNet: classifier = Sequential(Dropout, Linear)
        modelo.classifier[-1] = nn.Linear(modelo.classifier[-1].in_features, n_classes)
        cabeca = modelo.classifier
    return modelo, cabeca


def congelar_backbone(modelo: nn.Module, cabeca: nn.Module) -> None:
    """Congela a rede inteira, menos a cabeça classificadora (fase 1 do treino)."""
    for p in modelo.parameters():
        p.requires_grad = False
    for p in cabeca.parameters():
        p.requires_grad = True


def descongelar_tudo(modelo: nn.Module) -> None:
    """Libera todos os parâmetros para o ajuste fino (fase 2 do treino)."""
    for p in modelo.parameters():
        p.requires_grad = True


def modo_treino(modelo: nn.Module) -> None:
    """Coloca o modelo em modo de treino, mas mantém congeladas as estatísticas
    das camadas de BatchNorm que não estão sendo treinadas (preserva o ImageNet)."""
    modelo.train()
    for m in modelo.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def n_parametros(modelo: nn.Module) -> tuple[int, int]:
    """Total de parâmetros do modelo e quantos deles são treináveis."""
    total = sum(p.numel() for p in modelo.parameters())
    treinaveis = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, treinaveis
