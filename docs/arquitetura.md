# Arquitetura

O projeto tem duas metades. Elas se encontram em dois arquivos: `racas.onnx`, a rede, e `modelo.json`, o contrato.

```mermaid
flowchart LR
    subgraph PC[No computador, em Python]
        A[dados] --> B[treinar] --> C[recusa] --> D[teste-final] --> E[exportar]
    end
    E --> F[(racas.onnx<br>modelo.json)]
    subgraph NAV[No navegador, em JavaScript]
        G[foto] --> H[preparo.js] --> I[rede.js] --> J[regra.js] --> K[tela.js]
    end
    F --> I
    F --> J
```

- **O Python** baixa, separa, treina, mede e exporta. Não fica ligado em produção.
- **O navegador** baixa a rede uma vez e faz a conta no aparelho da pessoa. Por isso o custo não cresce com as visitas.
- **O `modelo.json`** leva as raças, os cortes, a temperatura e os números do teste. O site não repete nenhum deles à mão.

## Onde fica cada coisa

| Arquivo | O que faz |
|---|---|
| `config.toml` | Todos os números que mudam o resultado |
| `src/racas/dados/` | `baixar`, `conferir` (acha fotos parecidas), `separar`, `externas` |
| `src/racas/modelo/` | `preparo` da foto, `redes` prontas, treino `simples` (o escolhido) e `completo` |
| `src/racas/avaliacao/` | `medidas`, `comparar`, `previsao` (a regra), `recusa`, `final`, `graficos` |
| `src/racas/exportar.py` | Gera os dois arquivos do site e confere em 100 fotos se a rede continua igual |
| `src/racas/servir.py` | Abre o site no computador com os cabeçalhos de segurança da publicação |
| `site/js/` | `preparo`, `rede`, `regra`, `tela` e `nomes` em português |

## Como o resultado é protegido

- **Separação:** a validação escolhe, e o teste mede uma vez, no fim. Um teste automático falha se uma foto aparecer em duas partes.
- **Reprodução:** sorteio fixo, versões exatas e SHA-256 dos arquivos baixados. O treino simples repetiu os mesmos pesos neste computador.
  Em outros computadores, pequenas diferenças são possíveis e ainda não foram medidas.
- **As duas metades iguais:** o preparo da foto e a regra existem em Python e em JavaScript. Os testes comparam as duas versões.

## Segurança e privacidade

O arquivo `site/_headers` só permite que a página converse com o próprio site. A foto não tem para onde ir. Não há login, cookies,
banco de dados nem contagem de visitas. A Cloudflare recebe o endereço de internet de quem visita, como qualquer hospedagem.

A cada `push` na branch `main`, a Cloudflare publica a pasta `site/`. A configuração está em [`nuvem/`](../nuvem/README.md).
