"""Abre o site no próprio computador, com os mesmos cabeçalhos de segurança que a Cloudflare vai usar."""
from fnmatch import fnmatch
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from racas.config import RAIZ

SITE, PORTA = RAIZ / "site", 8606


def ler_cabecalhos():
    regras, atual = [], None
    for linha in (SITE / "_headers").read_text(encoding="utf-8").splitlines():
        if linha.startswith("/"):
            atual = linha.strip()
        elif linha.strip():
            regras.append((atual, *linha.strip().split(": ", 1)))
    return regras


class Pagina(SimpleHTTPRequestHandler):
    extensions_map = SimpleHTTPRequestHandler.extensions_map | {".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self):
        for caminho, nome, valor in ler_cabecalhos():
            if nome != "Cache-Control" and fnmatch(self.path.split("?")[0], caminho):
                self.send_header(nome, valor)
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *_):
        pass


def main():
    print(f"Site aberto em http://localhost:{PORTA}  (Ctrl+C para fechar)", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", PORTA), partial(Pagina, directory=str(SITE))).serve_forever()
    except KeyboardInterrupt:
        print("fechado")
