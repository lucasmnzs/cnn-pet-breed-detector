# Publicação na Cloudflare

A Cloudflare fica ligada ao GitHub. Cada `push` na branch `main` publica a pasta `site/` de novo, sozinha.

| Campo no painel | Valor |
|---|---|
| Nome do projeto | `que-raca-e-essa` |
| Comando de build | vazio |
| Comando de deploy | `npx wrangler deploy` |
| Diretório raiz | `nuvem` |

O diretório raiz importa: a partir dele, a Cloudflare não vê o `requirements.txt` e não tenta instalar o PyTorch, que o site não usa.
