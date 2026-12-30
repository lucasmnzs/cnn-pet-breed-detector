"""As redes prontas e a troca da camada final.

As redes NÃO foram criadas neste projeto: são prontas, treinadas na ImageNet e distribuídas pelo torchvision.
Aqui elas são baixadas sozinhas na primeira vez, e só a parte das 37 raças é ensinada por nós.
"""
import ctypes
import random
import sys

import numpy as np
import torch
from torch import nn
from torchvision import models

from racas.arquivos import baixar
from racas.config import MODELOS, SORTEIO
from racas.modelo.preparo import normalizar

ENDERECO = "https://download.pytorch.org/models/"
REDES = {  # nome: (função que monta, arquivo com os pesos prontos, SHA-256 esperado)
    "mobilenet": (models.mobilenet_v3_large, "mobilenet_v3_large-5c1a4163.pth",
                  "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"),
    "efficientnet": (models.efficientnet_b0, "efficientnet_b0_rwightman-7f5810bc.pth",
                     "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"),
}
ESCOLHIDA = "efficientnet"
# Posições dos cães e dos gatos domésticos entre as 1.000 categorias da ImageNet.
CAES, GATOS = slice(151, 269), slice(281, 286)


def preparar_ambiente():
    """Sorteio fixo e prioridade baixa, para o computador continuar usável."""
    random.seed(SORTEIO)
    np.random.seed(SORTEIO)
    torch.manual_seed(SORTEIO)
    if sys.platform == "win32":
        nucleo = ctypes.WinDLL("kernel32")
        nucleo.GetCurrentProcess.restype = ctypes.c_void_p
        nucleo.SetPriorityClass(ctypes.c_void_p(nucleo.GetCurrentProcess()), 0x4000)


def pesos_prontos(nome):
    _, arquivo, esperado = REDES[nome]
    return torch.load(baixar(ENDERECO + arquivo, MODELOS / "prontos" / arquivo, esperado), weights_only=True)


def montar(nome, racas=37):
    """Rede pronta com a última camada trocada por uma de 37 raças."""
    rede = REDES[nome][0](weights=None)
    rede.load_state_dict(pesos_prontos(nome))
    entrada = next(m for m in rede.classifier if isinstance(m, nn.Linear)).in_features
    rede.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(entrada, racas))
    return rede.to(memory_format=torch.channels_last)


def abrir_modelo(arquivo):
    """Abre um modelo já treinado neste projeto. Os pesos prontos não são necessários."""
    guardado = torch.load(MODELOS / f"{arquivo}.pt", weights_only=True)
    rede = REDES[guardado["rede"]][0](weights=None)
    entrada = next(m for m in rede.classifier if isinstance(m, nn.Linear)).in_features
    rede.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(entrada, len(guardado["racas"])))
    rede.load_state_dict(guardado["pesos"])
    return rede.to(memory_format=torch.channels_last).eval()


def resumir(rede, x):
    """Os cerca de mil números que resumem a foto, antes da camada final."""
    return torch.flatten(rede.avgpool(rede.features(x)), 1)


@torch.inference_mode()
def resumos(rede, fotos):
    rede.eval()
    return torch.cat([resumir(rede, normalizar(torch.stack(fotos[i:i + 64]))) for i in range(0, len(fotos), 64)])


@torch.inference_mode()
def notas(rede, fotos):
    """37 notas por foto. Viram porcentagem depois do softmax."""
    rede.eval()
    return torch.cat([rede(normalizar(torch.stack(fotos[i:i + 64]))) for i in range(0, len(fotos), 64)])
