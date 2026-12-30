# Como rodar

Precisa do Python 3.13, de internet na primeira vez e de uns 4 GB livres. Não precisa de placa de vídeo nem de conta em nenhum site.

## No VS Code

1. Abra o VS Code e vá em **Arquivo > Abrir Pasta**. Escolha a pasta do projeto, a que tem o `config.toml`.
2. Instale a extensão **Python**, da Microsoft, se ela ainda não estiver instalada.
3. Aperte `Ctrl+Shift+P`, escolha **Python: Select Interpreter** e marque o que tem `.venv` no nome.
   Se ele não aparecer, crie o ambiente com os dois comandos da seção "Primeira vez" e tente de novo.
4. Abra o terminal em **Terminal > Novo Terminal** e use os comandos abaixo.

## Primeira vez

O primeiro comando cria um ambiente só do projeto. O segundo instala as versões exatas das bibliotecas.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

No Mac e no Linux, troque `.venv\Scripts\python` por `.venv/bin/python` em todos os comandos.

## Os comandos, na ordem

| Comando | O que faz |
|---|---|
| `.venv\Scripts\python -m racas dados` | Baixa as fotos de Oxford (cerca de 800 MB), confere e separa em treino, validação e teste |
| `.venv\Scripts\python -m racas treinar` | Baixa as redes prontas e ensina as 37 raças. Leva poucos minutos |
| `.venv\Scripts\python -m racas externas` | Baixa as fotos que o modelo não deveria reconhecer |
| `.venv\Scripts\python -m racas recusa` | Compara os cortes do "não reconheci" |
| `.venv\Scripts\python -m racas teste-final` | Mede o modelo escolhido nas fotos de teste |
| `.venv\Scripts\python -m racas graficos` | Desenha os gráficos em `docs/figuras/` |
| `.venv\Scripts\python -m racas exportar` | Gera os arquivos da rede para o site |
| `.venv\Scripts\python -m racas site` | Abre o site em `http://localhost:8606`. Para fechar, `Ctrl+C` |
| `.venv\Scripts\python -m racas reconhecer foto.jpg` | Diz a raça de uma foto sua |

**Opcional:** `treinar-completo` ajusta as duas redes inteiras, em cerca de 1 hora, e `comparar` põe as quatro opções lado a lado.
Para ver a lista inteira: `.venv\Scripts\python -m racas -h`.

O que já foi baixado não é baixado de novo. Os resultados ficam na pasta `resultados/`.

## Notebook

O arquivo `notebook/historia.ipynb` conta a história do projeto, com os gráficos e as análises. Os gráficos já aparecem ao abrir.
Para rodar de novo, os comandos da tabela até `teste-final` precisam ter sido executados uma vez. O notebook leva menos de 1 minuto.

**No VS Code**

1. Instale a extensão **Jupyter**, da Microsoft, e abra `notebook/historia.ipynb`.
2. No canto superior direito, clique em **Selecionar Kernel > Ambientes Python** e escolha o que tem `.venv` no nome.
3. Clique em **Executar Tudo**.
4. Para usar uma foto sua, troque o caminho dentro de `testar(...)` e rode a célula com `Shift+Enter`.

**No navegador**

```powershell
.venv\Scripts\python -m jupyterlab notebook\historia.ipynb
```

Use o comando assim, e não `jupyter lab`. Se houver um Anaconda no computador, `jupyter lab` pode abrir o Jupyter dele, que não conhece
o projeto. Para fechar, volte ao terminal e aperte `Ctrl+C`.

**Deu `No module named 'racas'`?** O notebook está usando outro Python. Repita o passo 2 e escolha o `.venv`.

## Testes automáticos

```powershell
.venv\Scripts\python -m unittest discover testes
```

O próximo testa a parte do navegador e precisa do Node 22 ou mais novo:

```powershell
node --test testes/
```
