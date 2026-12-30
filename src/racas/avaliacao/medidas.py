"""Contas usadas nas avaliações. Nada aqui abre foto, grava arquivo ou desenha."""
from math import comb

import numpy as np

from racas.config import SORTEIO


def porcentagens(notas, temperatura=1.0):
    """Softmax. A temperatura acerta a confiança sem mudar a ordem das raças."""
    z = np.asarray(notas, dtype="float64") / temperatura
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def acertou(notas, racas, entre=1):
    ordem = np.argsort(-np.asarray(notas), axis=1, kind="stable")[:, :entre]
    return (ordem == np.asarray(racas)[:, None]).any(1)


def intervalo(valores, vezes=5000, funcao=np.mean):
    """Intervalo de 95% por bootstrap: sorteia as fotos de novo, com reposição, muitas vezes."""
    valores = np.asarray(valores)
    sorteio = np.random.default_rng(SORTEIO)
    contas = [funcao(valores[sorteio.integers(0, len(valores), len(valores))]) for _ in range(vezes)]
    return tuple(np.percentile(contas, [2.5, 97.5]))


def wilson(certos, total, z=1.959964):
    """Intervalo de 95% para uma proporção. Funciona bem com poucas fotos e perto de 0% ou 100%."""
    p = certos / total
    meio = (p + z * z / (2 * total)) / (1 + z * z / total)
    folga = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return meio - folga, meio + folga


def mcnemar(a, b):
    """Teste exato, só com as fotos em que uma opção acertou e a outra errou."""
    so_a, so_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = so_a + so_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(so_a, so_b) + 1)) / 2**n) if n else 1.0
    return so_a, so_b, p


def erro_log(probabilidades, racas):
    """Erro médio que castiga confiança alta em resposta errada."""
    return float(-np.log(probabilidades[np.arange(len(racas)), racas] + 1e-12).mean())


def ajustar_temperatura(notas, racas):
    """Procura a temperatura com o menor erro_log."""
    from scipy.optimize import minimize_scalar
    return float(minimize_scalar(lambda t: erro_log(porcentagens(notas, t), racas), bounds=(0.05, 10), method="bounded").x)


def erro_de_calibracao(confianca, certo, faixas=10):
    """ECE: distância média entre a confiança dita e o acerto real, em faixas com o mesmo número de fotos."""
    ordem = np.argsort(confianca, kind="stable")
    grupos = np.array_split(ordem, faixas)
    return float(sum(len(g) * abs(confianca[g].mean() - certo[g].mean()) for g in grupos) / len(ordem))
