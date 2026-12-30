"""Lê o config.toml e guarda os caminhos do projeto."""
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if not (RAIZ / "config.toml").exists():
    raise SystemExit("Não achei o config.toml. Instale com: pip install -r requirements.txt, dentro da pasta do projeto.")
CONFIG = tomllib.loads((RAIZ / "config.toml").read_text(encoding="utf-8"))
SORTEIO = CONFIG["sorteio"]

ORIGINAL = RAIZ / "dados" / "original"
FOTOS = ORIGINAL / "images"
EXTERNAS = RAIZ / "dados" / "externas"
LISTAS = RAIZ / "listas"
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
