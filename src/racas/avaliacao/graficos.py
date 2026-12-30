"""Os gráficos do projeto. Todos saem dos arquivos de resultados/ e nenhum abre foto ou roda a rede.

Cada função devolve uma figura. O notebook mostra as mesmas figuras que o comando `graficos` grava em docs/figuras/.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from racas.arquivos import ler_csv
from racas.avaliacao import medidas as m
from racas.avaliacao.previsao import responde
from racas.config import CONFIG, RAIZ, RESULTADOS
from racas.dados.listas import especies, ler_lista, nomes_das_racas

AZUL, LARANJA, VERDE = "#257de0", "#f47230", "#00b894"  # paleta conferida para daltonismo
TINTA, CINZA, GRADE, CLARO = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
AZUIS = LinearSegmentedColormap.from_list("azuis", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
ESTILO = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TINTA, "axes.labelcolor": CINZA, "axes.edgecolor": GRADE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRADE,
    "grid.linewidth": 0.8, "xtick.color": CINZA, "ytick.color": CINZA, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "figure.facecolor": "white", "savefig.facecolor": "white", "figure.constrained_layout.use": True,
}
plt.rcParams.update(ESTILO)


def bonito(raca):
    return raca.replace("_", " ").title()


def pct(x, casas=1):
    return f"{100 * x:.{casas}f}%".replace(".", ",")


def titulo(fig, principal, apoio):
    fig.suptitle(f"{principal}\n\n", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.985 - 0.29 / fig.get_figheight(), apoio, ha="left", va="top", fontsize=9.5, color=CINZA)


def eixo_pct(eixo, casas=0):
    eixo.set_major_formatter(lambda v, _: pct(v, casas))


def previsoes(parte="teste"):
    """Notas, porcentagens, raças certas e respostas da regra."""
    z = np.load(RESULTADOS / f"previsoes-{parte}.npz")
    fotos, racas = ler_lista(parte)
    if list(z["fotos"]) != fotos:
        raise SystemExit("As previsões guardadas são de outra lista. Rode o teste-final de novo.")
    return z["notas"], m.porcentagens(z["notas"], CONFIG["recusa"]["temperatura"]), racas, responde(z["notas"], z["bicho"], z["outra"])


def curvas():
    """Erro e acerto a cada volta do ajuste completo, nas duas redes."""
    fig, eixos = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey="row")
    for col, (rede, nome) in enumerate((("efficientnet", "EfficientNet-B0"), ("mobilenet", "MobileNetV3"))):
        linhas = ler_csv(RESULTADOS / f"treino-completo-{rede}.csv")
        v = np.arange(1, len(linhas) + 1)
        ler = lambda c: np.array([float(x[c]) for x in linhas])
        erro_v, a, b = ler("erro_validacao"), eixos[0, col], eixos[1, col]
        fica = int(erro_v.argmin())
        a.plot(v, ler("erro_treino"), color=LARANJA, label="Treino")
        a.plot(v, erro_v, color=AZUL, label="Validação")
        b.plot(v, ler("acerto_validacao"), color=AZUL)
        for eixo, serie in ((a, erro_v), (b, ler("acerto_validacao"))):
            eixo.plot(v[fica], serie[fica], "o", ms=9, color=AZUL, mec="white", mew=2)
            eixo.axvline(3.5, color=CINZA, lw=1.2, ls=(0, (5, 3)))
        guardada = round(ler("acerto_validacao")[fica] * 724) / 724  # o arquivo guarda só 4 casas
        b.annotate(f"volta guardada: {pct(guardada)}", (v[fica], guardada), xytext=(v[fica], 0.89), ha="center", fontsize=9,
                   arrowprops={"arrowstyle": "-", "color": CINZA, "lw": 0.8, "shrinkB": 6})
        a.set_title(nome, loc="left", fontsize=11)
        a.text(3.4, 0.03, "só a camada final", ha="right", fontsize=8.5, color=CINZA)
        a.text(3.6, 0.03, "rede inteira", ha="left", fontsize=8.5, color=CINZA)
        b.set_xlabel("Volta pelas fotos de treino")
        b.set_xticks(range(1, 12))
    eixos[0, 0].set(ylabel="Erro (menor é melhor)", ylim=(0, 2))
    eixos[1, 0].set(ylabel="Acerto na validação", ylim=(0.86, 0.97))
    eixo_pct(eixos[1, 0].yaxis)
    eixos[0, 0].yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    eixos[0, 0].set_yticks([0, 0.5, 1, 1.5, 2])
    eixos[0, 0].legend(loc="upper right")
    titulo(fig, "O ajuste completo aprende rápido e logo estaciona",
           "O erro de treino é maior porque usa fotos distorcidas de propósito e rótulos suavizados: não compare a altura das duas linhas.")
    return fig


def comparacao():
    """As quatro opções na validação, com intervalo de 95%."""
    nomes = {"simples-efficientnet": "EfficientNet, simples (escolhida)", "completo-efficientnet": "EfficientNet, ajuste completo",
             "completo-mobilenet": "MobileNet, ajuste completo", "simples-mobilenet": "MobileNet, simples"}
    linhas = sorted(ler_csv(RESULTADOS / "comparacao-validacao.csv"), key=lambda x: int(x["certas"]))
    fig, eixo = plt.subplots(figsize=(9, 3.4))
    for i, x in enumerate(linhas):
        cor, valor = (AZUL if x["opcao"] == "simples-efficientnet" else CINZA), int(x["certas"]) / int(x["fotos"])
        eixo.plot([float(x["ic95_baixo"]), float(x["ic95_alto"])], [i, i], color=cor, lw=2)
        eixo.plot(valor, i, "o", ms=10, color=cor, mec="white", mew=2)
        p = "referência" if x["opcao"] == "simples-efficientnet" else "p = " + f"{float(x['p_mcnemar']):.4f}".rstrip("0").rstrip(".").replace(".", ",")
        eixo.text(0.972, i, f"{pct(valor)}    {p}", va="center", fontsize=9.5)
    eixo.set_yticks(range(len(linhas)), [nomes[x["opcao"]] for x in linhas], color=TINTA)
    eixo.set(xlim=(0.88, 0.995), ylim=(-0.6, 3.6), xlabel="Acerto na 1ª resposta, nas 724 fotos de validação")
    eixo.set_xticks([0.88, 0.90, 0.92, 0.94, 0.96])
    eixo.grid(axis="y", visible=False)
    eixo_pct(eixo.xaxis)
    titulo(fig, "A opção simples empata com o ajuste completo",
           "Ponto: acerto. Linha: intervalo de 95% por bootstrap. p: teste de McNemar contra a escolhida, nas mesmas fotos.")
    return fig


def confusao(parte="teste"):
    """Matriz de confusão 37 x 37, em porcentagem da raça certa. Gatos primeiro."""
    notas, _, racas, _ = previsoes(parte)
    tipo, nomes = np.array(especies()), nomes_das_racas()
    ordem = sorted(range(37), key=lambda i: (tipo[i] != "gato", nomes[i].lower()))
    t = confusion_matrix(racas, notas.argmax(1), labels=ordem)
    p = t / t.sum(1, keepdims=True)
    fig, eixo = plt.subplots(figsize=(12, 11.4))
    eixo.grid(False)
    imagem = eixo.imshow(np.sqrt(p), cmap=AZUIS, vmin=0, vmax=1)  # a raiz deixa os erros pequenos visíveis
    for i, j in np.argwhere(t):
        eixo.text(j, i, t[i, j], ha="center", va="center", fontsize=7, color="white" if p[i, j] > 0.25 else TINTA)
    corte = (tipo == "gato").sum() - 0.5
    eixo.axhline(corte, color=CINZA, lw=1)
    eixo.axvline(corte, color=CINZA, lw=1)
    eixo.set_xticks(range(37), [bonito(nomes[i]) for i in ordem], rotation=90, fontsize=8)
    eixo.set_yticks(range(37), [bonito(nomes[i]) for i in ordem], fontsize=8)
    eixo.set(xlabel="Raça que o modelo respondeu", ylabel="Raça certa")
    eixo.spines[:].set_visible(False)
    barra = fig.colorbar(imagem, shrink=0.5, ticks=np.sqrt([0, 0.02, 0.1, 0.25, 0.5, 1]))
    barra.ax.set_yticklabels(["0%", "2%", "10%", "25%", "50%", "100%"])
    barra.outline.set_visible(False)
    barra.set_label("Parte das fotos da raça certa")
    entre = int((tipo[racas] != tipo[notas.argmax(1)]).sum())
    titulo(fig, "Os erros ficam entre raças parecidas",
           f"{len(racas)} fotos de teste. Número: quantidade de fotos. Linhas cinza separam gatos e cães: só {entre} fotos trocaram de espécie.")
    return fig


def roc(parte="teste"):
    """Curvas ROC, cada raça contra todas as outras."""
    _, p, racas, _ = previsoes(parte)
    alvo, grade = np.eye(37)[racas], np.linspace(0, 1, 20001)
    curvas_ = [roc_curve(alvo[:, i], p[:, i], drop_intermediate=False)[:2] for i in range(37)]
    aucs = np.array([roc_auc_score(alvo[:, i], p[:, i]) for i in range(37)])
    macro, micro = np.mean([np.interp(grade, x, y) for x, y in curvas_], axis=0), roc_curve(alvo.ravel(), p.ravel())[:2]
    pior = int(aucs.argmin())
    fig, eixos = plt.subplots(1, 2, figsize=(11, 5.3))
    for eixo in eixos:
        for i, (x, y) in enumerate(curvas_):
            eixo.plot(x, y, color=CLARO, lw=0.8, label="Cada raça" if i == 0 else None)
        eixo.plot(*curvas_[pior], color=LARANJA, label=f"{bonito(nomes_das_racas()[pior])}, a menor (AUC {aucs[pior]:.3f})".replace(".", ","))
        eixo.plot(grade, macro, color=AZUL, label=f"Média das raças (AUC {aucs.mean():.4f})".replace(".", ","))
        eixo.plot(*micro, color=VERDE, label=f"Todas juntas (AUC {roc_auc_score(alvo.ravel(), p.ravel()):.4f})".replace(".", ","))
        eixo.set_xlabel("Alarmes falsos: outras raças aceitas como esta")
        eixo_pct(eixo.xaxis)
        eixo_pct(eixo.yaxis)
    eixos[0].plot([0, 1], [0, 1], color=CINZA, lw=1.5, ls=(0, (6, 4)), label="Sorteio (AUC 0,5)")
    eixos[0].set(ylabel="Fotos da raça encontradas", xlim=(-0.01, 1), ylim=(0, 1.01))
    eixos[0].legend(loc="lower right", fontsize=9)
    eixos[1].set(xlim=(0, 0.05), ylim=(0.6, 1.005))
    eixos[0].set_title("Curva inteira", loc="left", fontsize=11)
    eixos[1].set_title("Aproximada no canto que importa", loc="left", fontsize=11)
    titulo(fig, "Curva ROC: cada raça se separa bem das outras 36",
           "Leia com cuidado: com 36 raças do outro lado, a AUC fica alta até em raças que o modelo confunde. O F1 mostra melhor os pontos fracos.")
    return fig


def por_raca(parte="teste"):
    """Precisão, cobertura e F1 de cada raça."""
    linhas = sorted(ler_csv(RESULTADOS / f"{parte}-por-raca.csv"), key=lambda x: float(x["f1"]))
    fig, eixo = plt.subplots(figsize=(9.5, 10.5))
    y = np.arange(37)
    pega = lambda c: np.array([float(x[c]) for x in linhas])
    eixo.hlines(y, np.minimum(pega("precisao"), pega("cobertura")), np.maximum(pega("precisao"), pega("cobertura")), color=CLARO, lw=2)
    for c, cor, nome in (("precisao", AZUL, "Precisão: quando diz a raça, acerta"), ("cobertura", LARANJA, "Cobertura: das fotos da raça, encontra")):
        eixo.plot(pega(c), y, "o", ms=8, color=cor, mec="white", mew=1.5, label=nome)
    for i, x in enumerate(linhas):
        eixo.text(1.025, i, f"{float(x['f1']):.2f}".replace(".", ","), va="center", fontsize=8.5)
    eixo.text(1.025, 37.1, "F1", fontsize=9, fontweight="bold")
    eixo.set_yticks(y, [f"{bonito(x['raca'])} ({'gato' if x['especie'] == 'gato' else 'cão'})" for x in linhas], fontsize=8.5, color=TINTA)
    eixo.set(xlim=(0.58, 1.07), ylim=(-0.7, 37.9))
    eixo.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    eixo.grid(axis="y", visible=False)
    eixo_pct(eixo.xaxis)
    fig.legend(loc="outside lower center", ncols=2, fontsize=9)
    pior = linhas[0]
    titulo(fig, f"{bonito(pior['raca'])} é o ponto mais fraco",
           "Do menor para o maior F1, que junta precisão e cobertura. São 88 a 100 fotos de teste por raça.")
    return fig


def calibracao(parte="teste", faixas=10):
    """A confiança dita contra o acerto real, com e sem o ajuste de temperatura."""
    notas, p, racas, _ = previsoes(parte)
    certo = m.acertou(notas, racas)
    fig, (eixo, h) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=(1.25, 1))
    eixo.plot([0, 1], [0, 1], color=CINZA, lw=1.5, ls=(0, (6, 4)), label="Confiança perfeita")
    for prob, cor, nome in ((m.porcentagens(notas), LARANJA, "Sem ajuste"), (p, AZUL, "Com ajuste, usado no site")):
        conf = prob.max(1)
        grupos = np.array_split(np.argsort(conf, kind="stable"), faixas)
        x, y = np.array([conf[g].mean() for g in grupos]), np.array([certo[g].mean() for g in grupos])
        lim = np.array([m.wilson(certo[g].sum(), len(g)) for g in grupos])
        eixo.errorbar(x, y, yerr=np.abs(lim.T - y), color=cor, marker="o", ms=8, mec="white", mew=1.5, elinewidth=1.2,
                      label=f"{nome} (erro médio {pct(m.erro_de_calibracao(conf, certo))})")
    eixo.set(xlim=(0.3, 1.01), ylim=(0.3, 1.02), xlabel="Confiança dita pelo modelo", ylabel="Acerto real")
    eixo.legend(loc="lower right", fontsize=9)
    eixo.set_title("Confiança contra acerto", loc="left", fontsize=11)
    caixas = np.linspace(0, 1, 21)
    h.hist(p.max(1), bins=caixas, color=AZUL, rwidth=0.9)
    h.set(xlabel="Confiança dita pelo modelo", ylabel="Fotos")
    h.axvline(CONFIG["recusa"]["confianca"], color=CINZA, lw=1.5, ls=(0, (6, 4)))
    h.text(CONFIG["recusa"]["confianca"] - 0.02, h.get_ylim()[1] * 0.93, "mínimo para responder: 60%", ha="right", fontsize=9)
    h.grid(axis="x", visible=False)
    h.set_title("Quantas fotos em cada confiança", loc="left", fontsize=11)
    for e in (eixo.xaxis, eixo.yaxis, h.xaxis):
        eixo_pct(e)
    titulo(fig, "Quando o modelo diz 80%, ele acerta perto de 80%",
           f"Teste dividido em {faixas} faixas com o mesmo número de fotos. Barras: intervalo de 95%. O ajuste veio da validação.")
    return fig


def responder_ou_nao(parte="teste"):
    """O que se ganha em acerto ao recusar as fotos com menos confiança."""
    notas, p, racas, ok = previsoes(parte)
    certo = m.acertou(notas, racas)
    ordem = np.argsort(-p.max(1), kind="stable")
    n = np.arange(1, len(ordem) + 1)
    acerto = np.cumsum(certo[ordem]) / n
    inicio = len(n) // 5
    fig, eixo = plt.subplots(figsize=(9, 4.6))
    eixo.plot(n[inicio:] / len(n), acerto[inicio:], color=AZUL, label="Só pela confiança")
    x, y = ok.mean(), certo[ok].mean()
    eixo.plot(x, y, "o", ms=11, color=LARANJA, mec="white", mew=2, label="Regra Equilibrada, usada no site")
    eixo.annotate(f"responde {pct(x)}\nacerta {pct(y)}", (x, y), xytext=(-14, -34), textcoords="offset points", ha="right", fontsize=9.5)
    eixo.annotate(f"responde tudo\nacerta {pct(certo.mean())}", (1, certo.mean()), xytext=(-6, -30), textcoords="offset points", ha="right", fontsize=9.5)
    eixo.set(xlabel="Fotos respondidas", ylabel="Acerto entre as respondidas", xlim=(0.2, 1.01), ylim=(0.9, 1.003))
    eixo_pct(eixo.xaxis)
    eixo_pct(eixo.yaxis)
    eixo.legend(loc="lower left", fontsize=9)
    titulo(fig, "Recusar as fotos duvidosas aumenta o acerto",
           "O ponto fica abaixo da linha porque a regra também procura raças de fora da lista, e isso custa algumas fotos boas.")
    return fig


def recusa(parte="teste"):
    """O que a regra recusa em cada tipo de foto, com intervalo de 95%."""
    r = json.loads((RESULTADOS / f"{parte}-resumo.json").read_text(encoding="utf-8"))
    fora, resp = r["fotos_de_fora_recusadas"], r["regra"]["respondidas"]
    dentro = {"quantas": resp["total"] - resp["quantas"], "total": resp["total"], "valor": 1 - resp["valor"],
              "ic95": [1 - resp["ic95"][1], 1 - resp["ic95"][0]]}
    linhas = [("Raças da lista (recusar é ruim)", dentro, LARANJA), ("Gatos fora da lista", fora["gatos_fora_da_lista"], AZUL),
              ("Cães fora da lista", fora["caes_fora_da_lista"], AZUL), ("Outros animais", fora["outro_animal"], AZUL),
              ("Objetos, lugares e pessoas", fora["objeto"], AZUL)]
    fig, eixo = plt.subplots(figsize=(9, 3.9))
    for i, (_, x, cor) in enumerate(linhas):
        eixo.plot(x["ic95"], [i, i], color=cor)
        eixo.plot(x["valor"], i, "o", ms=10, color=cor, mec="white", mew=2)
        eixo.text(1.04, i, f"{pct(x['valor'], 0)}  ({x['quantas']} de {x['total']})", va="center", fontsize=9.5)
    eixo.set_yticks(range(5), [x[0] for x in linhas], color=TINTA)
    eixo.set(xlim=(0, 1.32), ylim=(-0.6, 4.6), xlabel="Fotos em que o modelo diz \"não reconheci\"")
    eixo.set_xticks([0, 0.25, 0.5, 0.75, 1])
    eixo.grid(axis="y", visible=False)
    eixo_pct(eixo.xaxis)
    titulo(fig, "Objetos são barrados; raças de fora ainda escapam",
           "Fotos que não ajudaram a escolher a regra. Linha: intervalo de 95%, largo onde há poucas fotos.")
    return fig


TODOS = {"1-curvas": curvas, "2-comparacao": comparacao, "3-confusao": confusao, "4-roc": roc, "5-por-raca": por_raca,
         "6-calibracao": calibracao, "7-responder-ou-nao": responder_ou_nao, "8-recusa": recusa}


def main():
    pasta = RAIZ / "docs" / "figuras"
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, desenhar in TODOS.items():
        try:
            fig = desenhar()
        except FileNotFoundError as erro:
            print(f"pulei {nome}: falta {erro.filename}. O guia mostra o comando que cria esse arquivo.")
            continue
        fig.savefig(pasta / f"{nome}.png")
        plt.close(fig)
        print(f"docs/figuras/{nome}.png")
