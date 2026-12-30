"""Teste final do modelo e da regra já escolhidos.

O teste não pode orientar nenhuma escolha. Se algo mudar por causa deste resultado, ele deixa de ser uma medida justa.
"""
import json

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from racas.arquivos import gravar_csv, ler_csv
from racas.avaliacao import medidas as m
from racas.avaliacao.previsao import guardar, prever, responde
from racas.config import CONFIG, LISTAS, RESULTADOS
from racas.dados.listas import especies, ler_lista, nomes_das_racas
from racas.modelo.redes import preparar_ambiente


def taxa(certos):
    """Quantidade, total, proporção e intervalo de 95%."""
    certos = np.asarray(certos)
    baixo, alto = m.wilson(certos.sum(), len(certos))
    return {"quantas": int(certos.sum()), "total": len(certos), "valor": round(float(certos.mean()), 4),
            "ic95": [round(float(baixo), 4), round(float(alto), 4)]}


def avaliar(parte, parte_externa):
    fotos, racas = ler_lista(parte)
    notas, bicho, outra = prever(fotos)
    guardar(parte, fotos, notas, bicho, outra)
    p, previstas, nomes = m.porcentagens(notas, CONFIG["recusa"]["temperatura"]), notas.argmax(1), nomes_das_racas()
    certo, ok, tipo = m.acertou(notas, racas), responde(notas, bicho, outra), np.array(especies())
    precisao, cobertura, f1, n = precision_recall_fscore_support(racas, previstas, labels=range(37), average=None, zero_division=0)
    um_contra_todos = np.eye(37)[racas]
    aucs = [roc_auc_score(um_contra_todos[:, i], p[:, i]) for i in range(37)]
    resumo = {
        "parte": parte,
        "acerto": taxa(certo),
        "acerto_entre_3": taxa(m.acertou(notas, racas, 3)),
        "acertou_se_e_cao_ou_gato": taxa(tipo[previstas] == tipo[racas]),
        "f1_medio": round(float(f1.mean()), 4),
        "auc_media_por_raca": round(float(np.mean(aucs)), 4),
        "auc_todas_juntas": round(float(roc_auc_score(um_contra_todos.ravel(), p.ravel())), 4),
        "erro_log": round(m.erro_log(p, racas), 4),
        "erro_de_calibracao": round(m.erro_de_calibracao(p.max(1), certo), 4),
        "erro_de_calibracao_sem_ajuste": round(m.erro_de_calibracao(m.porcentagens(notas).max(1), certo), 4),
        "regra": {"respondidas": taxa(ok), "acerto_nas_respondidas": taxa(certo[ok]), "certas_recusadas": taxa(certo & ~ok)},
    }
    fora = [x for x in ler_csv(LISTAS / "externas.csv") if x["parte"] == parte_externa]
    saidas = prever([x["foto"] for x in fora], externas=True)
    guardar(f"externas-{parte_externa}", [x["foto"] for x in fora], *saidas)
    recusou, grupo = ~responde(*saidas), np.array([x["grupo"] for x in fora])
    gato = np.array(["cat" in x["busca"] for x in fora])
    resumo["fotos_de_fora_recusadas"] = {g: taxa(recusou[grupo == g]) for g in ("fora_da_lista", "outro_animal", "objeto")} | {
        "caes_fora_da_lista": taxa(recusou[(grupo == "fora_da_lista") & ~gato]),
        "gatos_fora_da_lista": taxa(recusou[(grupo == "fora_da_lista") & gato])}

    gravar_csv(RESULTADOS / f"{parte}-por-raca.csv", "raca especie fotos precisao cobertura f1 auc respondidas",
               [[nomes[i], tipo[i], n[i], f"{precisao[i]:.4f}", f"{cobertura[i]:.4f}", f"{f1[i]:.4f}", f"{aucs[i]:.4f}",
                 f"{ok[racas == i].mean():.4f}"] for i in range(37)])
    trocas = confusion_matrix(racas, previstas, labels=range(37))
    np.fill_diagonal(trocas, 0)
    gravar_csv(RESULTADOS / f"{parte}-trocas.csv", "raca_certa raca_prevista vezes",
               sorted([[nomes[i], nomes[j], trocas[i, j]] for i, j in np.argwhere(trocas)], key=lambda x: (-x[2], x[0], x[1])))
    texto = json.dumps(resumo, ensure_ascii=False, indent=2)
    (RESULTADOS / f"{parte}-resumo.json").write_text(texto + "\n", encoding="utf-8")
    print(texto)


def main():
    preparar_ambiente()
    avaliar("teste", "medida")
