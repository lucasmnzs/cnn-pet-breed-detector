"""Calibra a confiança e mostra o que cada corte do "não reconheci" ganha e perde.

Usa a validação e a metade "ajuste" das fotos de fora. A metade "medida" fica guardada para depois da escolha.
"""
import numpy as np

from racas.arquivos import gravar_csv, ler_csv
from racas.avaliacao import medidas as m
from racas.avaliacao.previsao import guardar, prever
from racas.config import LISTAS, RESULTADOS
from racas.dados.listas import ler_lista
from racas.modelo.redes import preparar_ambiente

CORTES_BICHO = (0.05, 0.10, 0.20, 0.30, 0.50)
BICHO = 0.10  # filtro de bicho usado ao comparar os outros dois cortes
CORTES_CONFIANCA = (0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
CORTES_OUTRA = (None, 0.50, 0.30, 0.20)  # None: sem o aviso de outra raça


def main():
    preparar_ambiente()
    fotos, racas = ler_lista("validacao")
    notas, bicho, outra = prever(fotos)
    guardar("validacao", fotos, notas, bicho, outra)
    fora = [x for x in ler_csv(LISTAS / "externas.csv") if x["parte"] == "ajuste"]
    grupo = np.array([x["grupo"] for x in fora])
    notas_f, bicho_f, outra_f = prever([x["foto"] for x in fora], externas=True)
    guardar("externas-ajuste", [x["foto"] for x in fora], notas_f, bicho_f, outra_f)

    t = m.ajustar_temperatura(notas, racas)
    certo = m.acertou(notas, racas)
    for nome, temp in (("sem ajuste", 1.0), ("com ajuste", t)):
        p = m.porcentagens(notas, temp)
        print(f"{nome}: temperatura {temp:.3f} | erro {m.erro_log(p, racas):.4f} | calibração {m.erro_de_calibracao(p.max(1), certo):.4f}")
    conf, conf_f = m.porcentagens(notas, t).max(1), m.porcentagens(notas_f, t).max(1)

    print("\nfiltro de bicho: parte aceita em cada grupo")
    linhas = []
    for c in CORTES_BICHO:
        linhas.append([c, f"{(bicho >= c).mean():.4f}"] + [f"{(bicho_f[grupo == g] >= c).mean():.4f}"
                      for g in ("fora_da_lista", "outro_animal", "objeto")])
        print(*linhas[-1])
    gravar_csv(RESULTADOS / "cortes-bicho.csv", "corte validacao fora_da_lista outro_animal objeto", linhas)

    # A regra completa: parece um bicho, a confiança basta e a rede pronta não acusa outra raça.
    gato = np.array(["cat" in x["busca"] for x in fora])[grupo == "fora_da_lista"]
    print("\nregra completa, com filtro de bicho", BICHO)
    print("confiança | outra raça | respondidas | acerto nelas | certas recusadas | fora da lista recusadas (IC 95%) | cães | gatos")
    linhas = []
    for o in CORTES_OUTRA:
        limite = 2.0 if o is None else o
        for c in CORTES_CONFIANCA:
            ok = (bicho >= BICHO) & (conf >= c) & (outra < limite)
            nao = ~((bicho_f >= BICHO) & (conf_f >= c) & (outra_f < limite))[grupo == "fora_da_lista"]
            baixo, alto = m.wilson(nao.sum(), len(nao))
            linhas.append([c, o or "sem"] + [f"{x:.4f}" for x in (ok.mean(), certo[ok].mean(), (certo & ~ok).mean(), nao.mean(),
                                                                  baixo, alto, nao[~gato].mean(), nao[gato].mean())])
            print(*linhas[-1])
    gravar_csv(RESULTADOS / "cortes-confianca.csv", "corte_confianca corte_outra_raca respondidas acerto_nas_respondidas "
               "certas_recusadas fora_recusadas ic95_baixo ic95_alto caes_fora_recusados gatos_fora_recusados", linhas)
