"""Passa as fotos pela rede escolhida uma vez e guarda o que as análises precisam."""
import numpy as np
import torch
from torchvision.models import EfficientNet_B0_Weights

from racas.avaliacao.medidas import porcentagens
from racas.config import CONFIG, EXTERNAS, FOTOS, RESULTADOS
from racas.dados.listas import nomes_das_racas
from racas.modelo.preparo import abrir, carregar, centro
from racas.modelo.redes import CAES, ESCOLHIDA, GATOS, abrir_modelo, pesos_prontos, resumos


# Como a ImageNet chama as nossas raças de cães. Shiba Inu, Havanese e American Bulldog não existem nela.
NA_IMAGENET = {
    "american_pit_bull_terrier": ["American Staffordshire terrier", "Staffordshire bullterrier"],
    "staffordshire_bull_terrier": ["American Staffordshire terrier", "Staffordshire bullterrier"],
    "basset_hound": ["basset"], "beagle": ["beagle"], "boxer": ["boxer"], "chihuahua": ["Chihuahua"],
    "english_cocker_spaniel": ["cocker spaniel"], "english_setter": ["English setter"],
    "german_shorthaired": ["German short-haired pointer"], "great_pyrenees": ["Great Pyrenees"],
    "japanese_chin": ["Japanese spaniel"], "keeshond": ["keeshond"], "leonberger": ["Leonberg"],
    "miniature_pinscher": ["miniature pinscher"], "newfoundland": ["Newfoundland"], "pomeranian": ["Pomeranian"],
    "pug": ["pug"], "saint_bernard": ["Saint Bernard"], "samoyed": ["Samoyed"], "scottish_terrier": ["Scotch terrier"],
    "wheaten_terrier": ["soft-coated wheaten terrier"], "yorkshire_terrier": ["Yorkshire terrier"],
}


def cao_de_fora():
    """Posições, na ImageNet, dos cães que não estão na nossa lista."""
    nomes = EfficientNet_B0_Weights.IMAGENET1K_V1.meta["categories"]
    nossas = {n for lista in NA_IMAGENET.values() for n in lista}
    return [i for i in range(CAES.start, CAES.stop) if nomes[i] not in nossas]


def outra_raca(mil, notas):
    """Maior chance que a rede pronta dá a um cão fora da nossa lista (Labrador, Poodle...).

    Só vale quando a nossa resposta é um cão que a ImageNet também conhece. Nos outros casos, devolve zero.
    """
    vale = np.array([n in NA_IMAGENET for n in nomes_das_racas()])
    return mil[:, cao_de_fora()].max(1) * vale[notas.argmax(1)]


def passar(prontas):
    """Recebe fotos já preparadas. Devolve as 37 notas, a chance de haver um cão ou gato e o aviso de outra raça.

    A rede pronta já separava 1.000 categorias. Aproveitamos essa última camada original como filtro: somamos as
    chances de todas as raças de cães e gatos que ela conhece. O resumo da foto é o mesmo, então custa quase nada.
    """
    rede = abrir_modelo(f"simples-{ESCOLHIDA}")
    r = resumos(rede, prontas)
    original = pesos_prontos(ESCOLHIDA)
    with torch.inference_mode():
        mil = (r @ original["classifier.1.weight"].T + original["classifier.1.bias"]).softmax(1).numpy()
        notas = rede.classifier(r).numpy()
    return notas, mil[:, CAES].sum(1) + mil[:, GATOS].sum(1), outra_raca(mil, notas)


def prever(fotos, externas=False):
    return passar(carregar(fotos, pasta=EXTERNAS if externas else FOTOS))


def guardar(nome, fotos, notas, bicho, outra):
    RESULTADOS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTADOS / f"previsoes-{nome}.npz", fotos=np.array(fotos), notas=notas.astype("float32"),
                        bicho=bicho.astype("float32"), outra=outra.astype("float32"))


def responde(notas, bicho, outra):
    """Verdadeiro quando o site mostra uma raça. Falso quando diz "não reconheci"."""
    r = CONFIG["recusa"]
    confianca = porcentagens(notas, r["temperatura"]).max(1)
    return (bicho >= r["bicho"]) & (confianca >= r["confianca"]) & (outra < r["outra_raca"])


def reconhecer(caminho):
    """O que o site faz com uma foto: a decisão e as três raças mais prováveis."""
    notas, bicho, outra = passar([centro(abrir(caminho))])
    p, nomes = porcentagens(notas, CONFIG["recusa"]["temperatura"])[0], nomes_das_racas()
    return {"reconheceu": bool(responde(notas, bicho, outra)[0]), "chance_de_ser_cao_ou_gato": float(bicho[0]),
            "racas": [(nomes[i].replace("_", " ").title(), float(p[i])) for i in np.argsort(-p, kind="stable")[:3]]}
