"""Baixar arquivos com conferência, e ler e gravar tabelas."""
import csv
import hashlib
import urllib.request


def resumo(caminho, tipo="sha256"):
    with open(caminho, "rb") as f:
        return hashlib.file_digest(f, tipo).hexdigest()


def baixar(endereco, caminho, esperado, tipo="sha256", so_avisar=False):
    """Baixa se faltar. Recusa um arquivo diferente do esperado, ou só avisa."""
    if not caminho.exists():
        print(f"baixando {caminho.name}", flush=True)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        parcial = caminho.with_name(caminho.name + ".parcial")
        pedido = urllib.request.Request(endereco, headers={"User-Agent": "racas-educativo/1.0 (python-urllib)"})
        with urllib.request.urlopen(pedido, timeout=60) as r, open(parcial, "wb") as f:
            while bloco := r.read(1 << 20):
                f.write(bloco)
        parcial.replace(caminho)
    if resumo(caminho, tipo) != esperado:
        if so_avisar:
            print(f"aviso: {caminho.name} mudou no site de origem; a medida pode variar um pouco")
            return caminho
        raise SystemExit(f"{caminho.name}: o arquivo não é o esperado. Apague-o e rode de novo.")
    return caminho


def ler_csv(caminho):
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gravar_csv(caminho, colunas, linhas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(colunas.split())
        escritor.writerows(linhas)
