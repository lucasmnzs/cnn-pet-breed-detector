"""Leva a rede escolhida para o site: um arquivo ONNX e um modelo.json com tudo que o navegador precisa saber."""
import json

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from racas.arquivos import resumo
from racas.avaliacao.previsao import NA_IMAGENET, cao_de_fora, prever
from racas.config import CONFIG, RAIZ, RESULTADOS
from racas.dados.listas import especies, ler_lista, nomes_das_racas
from racas.modelo.preparo import DESVIO, MEDIA, carregar
from racas.modelo.redes import CAES, ESCOLHIDA, GATOS, abrir_modelo, pesos_prontos, preparar_ambiente, resumir

SAIDA = RAIZ / "site" / "modelo"


class ParaOSite(nn.Module):
    """Recebe a foto com cores de 0 a 255. Devolve as 37 notas, a chance de bicho e a maior chance de cão de fora."""

    def __init__(self):
        super().__init__()
        self.rede = abrir_modelo(f"simples-{ESCOLHIDA}").to(memory_format=torch.contiguous_format)
        prontos = pesos_prontos(ESCOLHIDA)
        self.original = nn.Linear(1280, 1000)
        self.original.load_state_dict({k: prontos[f"classifier.1.{k}"] for k in ("weight", "bias")})
        self.register_buffer("media", MEDIA[None] * 255)
        self.register_buffer("desvio", DESVIO[None] * 255)
        self.register_buffer("fora", torch.tensor(cao_de_fora()))

    def forward(self, foto):
        r = resumir(self.rede, (foto - self.media) / self.desvio)
        mil = self.original(r).softmax(1)
        bicho = mil[:, CAES].sum(1) + mil[:, GATOS].sum(1)
        return self.rede.classifier(r), bicho, mil.index_select(1, self.fora).amax(1)


def main():
    preparar_ambiente()
    SAIDA.mkdir(parents=True, exist_ok=True)
    arquivo = SAIDA / "racas.onnx"
    torch.onnx.export(ParaOSite().eval(), (torch.zeros(1, 3, 224, 224),), str(arquivo), dynamo=False, opset_version=17,
                      input_names=["foto"], output_names=["notas", "bicho", "cao_de_fora"])

    fotos = ler_lista("teste")[0][::37]
    esperado, _, _ = prever(fotos)
    sessao = ort.InferenceSession(str(arquivo), providers=["CPUExecutionProvider"])
    saidas = np.concatenate([sessao.run(["notas"], {"foto": f[None].numpy().astype("float32")})[0] for f in carregar(fotos)])
    diferenca = float(np.abs(saidas - esperado).max())
    if diferenca > 1e-3 or (saidas.argmax(1) != esperado.argmax(1)).any():
        raise SystemExit(f"O arquivo exportado não repete a rede original (diferença {diferenca:.5f}).")

    teste = json.loads((RESULTADOS / "teste-resumo.json").read_text(encoding="utf-8"))
    contrato = {
        "arquivo": arquivo.name, "bytes": arquivo.stat().st_size, "sha256": resumo(arquivo),
        "lado": CONFIG["foto"]["lado"], "menor_lado": CONFIG["foto"]["menor_lado"], "regra": CONFIG["recusa"],
        "racas": [{"id": n, "especie": e, "na_imagenet": n in NA_IMAGENET} for n, e in zip(nomes_das_racas(), especies())],
        "teste": {"fotos": teste["acerto"]["total"], "acerto": teste["acerto"]["valor"], "ic95": teste["acerto"]["ic95"],
                  "acerto_entre_3": teste["acerto_entre_3"]["valor"], "respondidas": teste["regra"]["respondidas"]["valor"],
                  "acerto_nas_respondidas": teste["regra"]["acerto_nas_respondidas"]["valor"]},
    }
    (SAIDA / "modelo.json").write_text(json.dumps(contrato, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{arquivo.name}: {arquivo.stat().st_size / 1e6:.1f} MB | {len(fotos)} fotos conferidas, maior diferença {diferenca:.6f}")
