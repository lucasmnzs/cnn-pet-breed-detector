"""Ajuste completo: a rede inteira aprende devagar. Serve de comparação com o treino simples.

Etapa A: só a camada final aprende. Etapa B: a rede inteira é ajustada.
Fica guardada a volta com o menor erro na validação.
"""
import math
import time

import torch
from torch import nn
from torchvision.transforms import v2

from racas.arquivos import gravar_csv
from racas.config import CONFIG, MODELOS, RESULTADOS, SORTEIO
from racas.dados.listas import ler_lista, nomes_das_racas
from racas.modelo.preparo import LADO, carregar, normalizar, reduzida
from racas.modelo.redes import REDES, montar, notas, preparar_ambiente, resumir

C = CONFIG["completo"]
variar = v2.Compose([
    v2.RandomResizedCrop(LADO, scale=(0.5, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25),
])


def uma_volta(rede, fotos, racas, perda, otimizador, agenda, so_a_final):
    """Passa uma vez por todas as fotos, em grupos. Devolve o erro médio."""
    # As médias internas (BatchNorm) ficam como vieram: com grupos de 32, reaprendê-las traria ruído.
    rede.eval()
    rede.classifier.train()
    soma, ordem = 0.0, torch.randperm(len(fotos))
    for i in range(0, len(ordem) - 1, C["lote"]):
        ids = ordem[i:i + C["lote"]]
        x = normalizar(torch.stack([variar(fotos[j]) for j in ids]))
        with torch.set_grad_enabled(not so_a_final):
            r = resumir(rede, x)
        erro = perda(rede.classifier(r), racas[ids])
        otimizador.zero_grad()
        erro.backward()
        otimizador.step()
        agenda.step()
        soma += erro.item() * len(ids)
    return soma / len(ordem)


def preparar_passos(rede, etapa, voltas, passos):
    final, corpo = rede.classifier.parameters(), rede.features.parameters()
    if etapa == "A":
        grupos = [{"params": final, "lr": C["passo_a"]}]
    else:
        grupos = [{"params": corpo, "lr": C["passo_b_corpo"]}, {"params": final, "lr": C["passo_b_final"]}]
    otimizador = torch.optim.AdamW(grupos, weight_decay=0.02)
    # Aquece na primeira volta e depois diminui aos poucos. Sem isso, o começo da etapa B bagunça a camada final.
    aquecer, total = passos if etapa == "B" else 1, voltas * passos
    agenda = torch.optim.lr_scheduler.LambdaLR(otimizador, lambda n: min(
        (n + 1) / aquecer, 0.5 * (1 + math.cos(math.pi * min(1, max(0, n - aquecer) / (total - aquecer))))))
    return otimizador, agenda


def treinar(nome):
    preparar_ambiente()
    inicio = time.time()
    fotos_t, y_t = ler_lista("treino")
    fotos_v, y_v = ler_lista("validacao")
    y_t, y_v = torch.from_numpy(y_t), torch.from_numpy(y_v)
    treino, validacao = carregar(fotos_t, reduzida), carregar(fotos_v)
    rede = montar(nome)
    perda, perda_v = nn.CrossEntropyLoss(label_smoothing=0.1), nn.CrossEntropyLoss()
    diario, melhor, sem_melhora = [], math.inf, 0

    for etapa, voltas in (("A", C["voltas_a"]), ("B", C["voltas_b"])):
        otimizador, agenda = preparar_passos(rede, etapa, voltas, math.ceil(len(treino) / C["lote"]))
        for volta in range(1, voltas + 1):
            t = time.time()
            erro_t = uma_volta(rede, treino, y_t, perda, otimizador, agenda, etapa == "A")
            saida = notas(rede, validacao)
            erro_v = perda_v(saida, y_v).item()
            acerto = (saida.argmax(1) == y_v).float().mean().item()
            entre3 = (saida.topk(3).indices == y_v[:, None]).any(1).float().mean().item()
            diario.append([etapa, volta, f"{erro_t:.4f}", f"{erro_v:.4f}", f"{acerto:.4f}", f"{entre3:.4f}", round(time.time() - t)])
            print(*diario[-1], flush=True)
            if erro_v < melhor:
                melhor, sem_melhora = erro_v, 0
                torch.save({"rede": nome, "pesos": rede.state_dict(), "etapa": etapa, "volta": volta,
                            "acerto_validacao": acerto, "racas": nomes_das_racas(), "sorteio": SORTEIO},
                           MODELOS / f"completo-{nome}.pt")
            elif etapa == "B" and volta > C["voltas_b"] // 2:
                sem_melhora += 1
                if sem_melhora == C["paciencia"]:
                    print("parou: a validação deixou de melhorar", flush=True)
                    break
    gravar_csv(RESULTADOS / f"treino-completo-{nome}.csv",
               "etapa volta erro_treino erro_validacao acerto_validacao acerto_entre_3 segundos", diario)
    print(f"total: {(time.time() - inicio) / 60:.1f} min", flush=True)


def main():
    for nome in REDES:
        print(f"== {nome}", flush=True)
        treinar(nome)
