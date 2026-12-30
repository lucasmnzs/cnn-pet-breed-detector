"""Abre as fotos e as deixa do jeito que a rede espera."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps

from racas.config import CONFIG, FOTOS

LADO, MENOR = CONFIG["foto"]["lado"], CONFIG["foto"]["menor_lado"]
MEDIA = torch.tensor(CONFIG["foto"]["media"]).view(3, 1, 1)
DESVIO = torch.tensor(CONFIG["foto"]["desvio"]).view(3, 1, 1)


def abrir(caminho):
    with Image.open(caminho) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def para_tensor(im):
    return torch.from_numpy(np.array(im)).permute(2, 0, 1)


def inteira(im):
    """Encolhe a foto inteira. Nada é cortado, mas ela pode ficar achatada."""
    return para_tensor(im.resize((LADO, LADO), Image.BILINEAR))


def centro(im):
    """Quadrado do meio, reduzido, com uma pequena borda descartada. É o preparo usado no site."""
    b = (MENOR - LADO) // 2
    return para_tensor(ImageOps.fit(im, (MENOR, MENOR), Image.BILINEAR).crop((b, b, b + LADO, b + LADO)))


def reduzida(im):
    """Menor lado reduzido, sem cortar. Usada no ajuste completo, que faz os próprios recortes."""
    escala = MENOR / min(im.size)
    return para_tensor(im.resize([max(MENOR, round(x * escala)) for x in im.size], Image.BILINEAR))


def carregar(fotos, preparo=centro, pasta=FOTOS):
    with ThreadPoolExecutor(8) as grupo:
        return list(grupo.map(lambda f: preparo(abrir(pasta / f"{f}.jpg")), fotos))


def normalizar(lote):
    # channels_last muda só a ordem na memória: o treino ficou cerca de 60% mais rápido no processador usado.
    return ((lote.float() / 255 - MEDIA) / DESVIO).to(memory_format=torch.channels_last)
