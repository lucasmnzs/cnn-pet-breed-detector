"""Compara as quatro opções nas mesmas fotos de validação. Não toca no teste."""
from racas.arquivos import gravar_csv
from racas.avaliacao.medidas import acertou, intervalo, mcnemar
from racas.config import MODELOS, RESULTADOS
from racas.dados.listas import ler_lista
from racas.modelo.preparo import carregar
from racas.modelo.redes import ESCOLHIDA, REDES, abrir_modelo, notas, preparar_ambiente

REFERENCIA = f"simples-{ESCOLHIDA}"


def main():
    preparar_ambiente()
    nomes, racas = ler_lista("validacao")
    fotos = carregar(nomes)
    opcoes = [f"{jeito}-{nome}" for nome in REDES for jeito in ("simples", "completo")]
    faltam = [k for k in opcoes if not (MODELOS / f"{k}.pt").exists()]
    if faltam:
        print("sem estes modelos, a comparação fica parcial:", ", ".join(faltam))
    saidas = {k: notas(abrir_modelo(k), fotos).numpy() for k in opcoes if k not in faltam}
    certo = {k: acertou(s, racas) for k, s in saidas.items()}
    linhas = []
    for k, s in saidas.items():
        baixo, alto = intervalo(certo[k])
        so_ref, so_k, p = mcnemar(certo[REFERENCIA], certo[k])
        linhas.append([k, int(certo[k].sum()), len(racas), f"{certo[k].mean():.4f}", f"{baixo:.4f}", f"{alto:.4f}",
                       f"{acertou(s, racas, 3).mean():.4f}", so_ref, so_k, f"{p:.4f}"])
        print(*linhas[-1])
    if not faltam:
        gravar_csv(RESULTADOS / "comparacao-validacao.csv", "opcao certas fotos acerto ic95_baixo ic95_alto acerto_entre_3 "
                   "so_a_escolhida_acertou so_esta_acertou p_mcnemar", linhas)
