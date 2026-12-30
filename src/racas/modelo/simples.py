"""Treino simples: a rede pronta não muda e uma regressão logística aprende as 37 raças. É a opção escolhida."""
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from racas.config import CONFIG, MODELOS
from racas.dados.listas import ler_lista, nomes_das_racas
from racas.modelo.preparo import carregar
from racas.modelo.redes import REDES, montar, preparar_ambiente, resumos


def treinar(nome, fotos, racas):
    """A regressão vira a camada final, e o resultado é uma rede comum."""
    rede = montar(nome)
    x = resumos(rede, fotos).numpy()
    escala = StandardScaler().fit(x)
    reg = LogisticRegression(alpha=CONFIG["simples"]["penalidade"], max_iter=1000).fit(escala.transform(x), racas)
    pesos = reg.coef_ / escala.scale_
    with torch.no_grad():
        rede.classifier[1].weight.copy_(torch.from_numpy(pesos))
        rede.classifier[1].bias.copy_(torch.from_numpy(reg.intercept_ - pesos @ escala.mean_))
    return rede.eval()


def main():
    preparar_ambiente()
    nomes, racas = ler_lista("treino")
    fotos = carregar(nomes)
    for nome in REDES:
        rede = treinar(nome, fotos, racas)
        torch.save({"rede": nome, "pesos": rede.state_dict(), "racas": nomes_das_racas()}, MODELOS / f"simples-{nome}.pt")
        print(f"simples-{nome}: treinada com {len(fotos)} fotos", flush=True)
