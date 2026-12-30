// Testes do que roda no navegador. Uso: node --test testes/
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { NOMES } from "../site/js/nomes.js";
import { preparar } from "../site/js/preparo.js";
import { decidir, porcentagens } from "../site/js/regra.js";

const ler = (a) => JSON.parse(readFileSync(new URL(a, import.meta.url)));
const modelo = ler("../site/modelo/modelo.json");

test("o preparo da foto repete a Pillow", () => {
  for (const c of ler("preparo.json")) {
    const saida = preparar(Uint8Array.from(c.rgba), c.larg, c.alt, c.lado, c.menor);
    const maior = Math.max(...saida.map((v, i) => Math.abs(v - c.esperado[i])));
    assert.ok(maior <= 1, `${c.larg} x ${c.alt}: diferença de ${maior}`);
  }
});

test("toda raça tem nome em português", () => {
  assert.deepEqual(Object.keys(NOMES).sort(), modelo.racas.map((r) => r.id).sort());
});

test("as porcentagens somam 1, mesmo com notas enormes", () => {
  const p = porcentagens([1000, 999, -1000], 0.676);
  assert.ok(Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-12 && p[0] > p[1]);
});

test("cada corte da regra recusa sozinho", () => {
  const notas = (i, v = 20) => modelo.racas.map((_, k) => (k === i ? v : 0));
  const conhecida = modelo.racas.findIndex((r) => r.na_imagenet), nova = modelo.racas.findIndex((r) => !r.na_imagenet);
  const caso = (i, bicho, caoDeFora, v) => decidir({ notas: notas(i, v), bicho, caoDeFora }, modelo).decisao;
  assert.equal(caso(conhecida, 1, 0), "reconheci");
  assert.equal(caso(conhecida, 0.05, 0), "sem_bicho");
  assert.equal(caso(conhecida, 1, 0.6), "duvida");
  assert.equal(caso(nova, 1, 0.6), "reconheci"); // a ImageNet não conhece essa raça, então o aviso não vale
  assert.equal(caso(conhecida, 1, 0, 0.1), "duvida");
});
