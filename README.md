<p align="center">
  <img src="docs/capa.svg" width="760" alt="Uma gatinha tigrada, um Border Collie, um gato laranja e um pitbull em pixel art. Os três primeiros estão reconhecidos, e o pitbull tem confiança baixa e uma interrogação">
</p>

# Que raça é essa?

**Envie a foto de um cão ou gato. Uma rede neural diz a raça, entre 37, ou admite que não reconheceu.**

### [Abrir o site](https://que-raca-e-essa.lucca-menezes.workers.dev/)

Abre direto no navegador, sem instalar nada. Na primeira foto, o navegador baixa 36 MB, então prefira o Wi-Fi.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-treino-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-no_navegador-005CED?logo=onnx&logoColor=white)
![Custo](https://img.shields.io/badge/custo-zero-2E7D32)
![Licença](https://img.shields.io/badge/licença-MIT-2b2233)

A rede roda **dentro do navegador da pessoa**. A foto não é enviada, não há servidor para pagar e o site continua gratuito.

**Índice:** [Resultados](#resultados) · [Como funciona](#como-funciona) · [Pronto e feito aqui](#o-que-é-pronto-e-o-que-foi-feito-aqui) ·
[Limites](#limites) · [Como rodar](#como-rodar) · [Decisões](#decisões-de-projeto) · [Pastas](#pastas) · [Créditos](#créditos-e-licenças)

## Resultados

Medidos uma única vez, em **3.669 fotos que a rede nunca tinha visto**, depois que o modelo e as regras já estavam travados.

| Medida | Resultado | Intervalo de 95% |
|---|---|---|
| Acerto na primeira resposta | **93,0%** | 92,1% a 93,8% |
| Raça certa entre as três primeiras | **99,2%** | 98,8% a 99,4% |
| Fotos respondidas com o "não reconheci" ligado | 92,9% | 92,0% a 93,7% |
| Acerto entre as respondidas | **95,1%** | 94,3% a 95,8% |

Os erros ficam entre raças parecidas: só 2 fotos trocaram cão por gato. A raça mais difícil é o American Pit Bull Terrier, com 62 acertos
em 100. Em 21 fotos, ele foi confundido com o Staffordshire Bull Terrier.

![Precisão, cobertura e F1 de cada raça](docs/figuras/5-por-raca.png)

**Análise completa:** [notebook com a história do projeto](notebook/historia.ipynb), com matriz de confusão, curvas ROC, calibração, teste de
McNemar e intervalos de confiança.

## Como funciona

```mermaid
flowchart LR
    A[Foto] --> B[Quadrado do meio<br>224 x 224]
    B --> C[EfficientNet-B0<br>pronta]
    C --> D[1.280 números<br>que resumem a foto]
    D --> E[Camada final<br>treinada aqui]
    D --> F[Camada original<br>da rede pronta]
    E --> G{Regra}
    F --> G
    G --> H[Três raças<br>mais prováveis]
    G --> I[Não reconheci]
```

O modelo usa **transferência de aprendizado**: aproveita uma rede que já aprendeu a enxergar formas e texturas e ensina só a parte final.

A resposta só aparece quando três condições valem:

1. a rede vê um cão ou gato na foto;
2. a confiança na primeira raça é de pelo menos 60%;
3. a rede pronta não acusa um cão de uma raça fora da lista.

## O que é pronto e o que foi feito aqui

| Pronto | Feito aqui |
|---|---|
| EfficientNet-B0, treinada pelo torchvision com a ImageNet | Camada final para as 37 raças |
| Fotos Oxford-IIIT Pet | Busca de fotos repetidas e separação sem vazamento |
| PyTorch, scikit-learn e ONNX Runtime Web | Calibração, regra do "não reconheci", avaliação e site |

## Limites

- **São só 37 raças.** Labrador, Golden Retriever, Poodle, Shih Tzu, Pastor Alemão e vira-lata não estão na lista.
- **O "não reconheci" falha com raças de fora.** Ele barrou 27 de 44 cães e gatos que não estão na lista (61%, intervalo de 47% a 74%). Os
  outros receberam uma raça errada. Já os 46 objetos e outros animais testados foram todos barrados.
- **Gatos são mais difíceis:** 87,5% de acerto, contra 95,6% nos cães.
- **O acerto com fotos de visitantes não foi medido ainda.** As fotos de teste vêm da mesma base do treino.
- **A rede pronta já conhecia muitas das raças de cães,** porque a ImageNet as inclui. Isso ajuda o resultado.

![O que a regra recusa em cada tipo de foto](docs/figuras/8-recusa.png)

## Como rodar

Precisa do Python 3.13 e de cerca de 4 GB livres. Não precisa de placa de vídeo, conta ou chave.

**1. Crie o ambiente e instale as versões exatas:**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**2. Abra o site no seu computador.** A rede treinada já vem junto:

```powershell
.venv\Scripts\python -m racas site
```

Depois, abra `http://localhost:8606`.

**3. Se quiser refazer tudo do zero,** baixe as fotos e treine. O treino da opção escolhida leva poucos minutos:

```powershell
.venv\Scripts\python -m racas dados
.venv\Scripts\python -m racas treinar
.venv\Scripts\python -m racas externas
.venv\Scripts\python -m racas teste-final
```

No Mac e no Linux, use `.venv/bin/python`. O [guia completo](docs/como-rodar.md) explica cada comando, o VS Code e o notebook.

**Testes automáticos.** O segundo comando precisa do Node 22 ou mais novo:

```powershell
.venv\Scripts\python -m unittest discover testes
node --test testes/
```

## Decisões de projeto

| Decisão | Motivo |
|---|---|
| Treino simples em vez de ajustar a rede inteira | Empataram na validação: 687 e 686 acertos em 724. O simples treina em cerca de 1 minuto, e o outro levou 32 |
| EfficientNet-B0 em vez de MobileNetV3 | Maior acerto. Contra a MobileNet com ajuste completo, porém, a diferença pode ser sorte (p = 0,16) |
| Tirar 69 fotos do treino | 40 eram quase iguais a fotos do teste e 29 eram repetidas. Com elas, a nota seria inflada |
| Calibrar a confiança | O erro de calibração caiu de 5,7% para 0,8% no teste |
| Rodar no navegador | Custo zero e privacidade. A troca é baixar 36 MB na primeira foto |
| Refazer em JavaScript a redução de imagem da Pillow | Em 130 fotos, o navegador e o Python deram a mesma raça e a mesma decisão |

O sorteio é fixo (`42`) e todos os números que mudam o resultado ficam no [`config.toml`](config.toml).

## Pastas

```text
src/racas/     código em Python: dados, modelo, avaliação e exportação
site/          o site, sem etapa de montagem
notebook/      a história do projeto, com as análises
listas/        qual foto foi para treino, validação e teste
resultados/    números medidos, em CSV e JSON
testes/        testes em Python e em JavaScript
docs/          guia, arquitetura e gráficos
nuvem/         configuração da publicação na Cloudflare
```

`dados/` e `modelos/` são criadas pelos comandos e não vão para o GitHub.

## Créditos e licenças

- **Código deste projeto:** [MIT](LICENSE).
- **Fotos de treino e teste:** [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), de Omkar Parkhi, Andrea Vedaldi, Andrew
  Zisserman e C. V. Jawahar (2012), CC BY-SA 4.0. Os direitos de cada imagem são dos donos originais. Elas não são republicadas aqui.
- **Fotos de fora da lista:** Wikimedia Commons. Autor, licença e link de cada uma estão em [`listas/externas.csv`](listas/externas.csv).
- **Rede pronta:** EfficientNet-B0 do [torchvision](https://github.com/pytorch/vision) (BSD-3), treinada com a ImageNet, cujas imagens foram
  liberadas para pesquisa não comercial. Este é um projeto de estudo, sem fins comerciais.
- **ONNX Runtime Web:** Microsoft, [MIT](site/ort/LICENSE).
