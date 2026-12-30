"""Os comandos do projeto. Uso: python -m racas <comando>"""
import argparse
import importlib

COMANDOS = {  # nome: (módulos na ordem, explicação)
    "dados": (["dados.baixar", "dados.conferir", "dados.separar"], "baixa, confere e separa as fotos"),
    "treinar": (["modelo.simples"], "treina a opção escolhida e a MobileNet simples (minutos)"),
    "treinar-completo": (["modelo.completo"], "ajusta as duas redes inteiras, para comparar (cerca de 1 hora)"),
    "externas": (["dados.externas"], "baixa as fotos de fora da base"),
    "comparar": (["avaliacao.comparar"], "compara as opções na validação"),
    "recusa": (["avaliacao.recusa"], "calibra a confiança e compara os cortes do não reconheci"),
    "teste-final": (["avaliacao.final"], "mede o modelo e a regra escolhidos nas fotos de teste"),
    "graficos": (["avaliacao.graficos"], "desenha os gráficos em docs/figuras"),
    "exportar": (["exportar"], "gera os arquivos da rede para o site"),
    "site": (["servir"], "abre o site no seu computador"),
}


def main():
    leitor = argparse.ArgumentParser(prog="python -m racas", description="Reconhece 37 raças de cães e gatos por foto.")
    sub = leitor.add_subparsers(dest="comando", required=True, metavar="comando")
    for nome, (_, ajuda) in COMANDOS.items():
        sub.add_parser(nome, help=ajuda)
    foto = sub.add_parser("reconhecer", help="diz a raça de uma foto sua")
    foto.add_argument("foto", help="caminho da foto")
    pedido = leitor.parse_args()
    if pedido.comando == "reconhecer":
        r = importlib.import_module("racas.avaliacao.previsao").reconhecer(pedido.foto)
        print("Reconheci:" if r["reconheceu"] else "Não reconheci com segurança. O mais parecido:")
        for raca, chance in r["racas"]:
            print(f"  {raca}: {100 * chance:.1f}%")
        return
    for modulo in COMANDOS[pedido.comando][0]:
        importlib.import_module(f"racas.{modulo}").main()


if __name__ == "__main__":
    main()
