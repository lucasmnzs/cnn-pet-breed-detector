// Baixa a rede e a roda no próprio aparelho, com o ONNX Runtime Web.
import * as ort from "../ort/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = new URL("../ort/", import.meta.url).href;
ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

export const MOTOR = 14848852; // bytes de ort/ort-wasm-simd-threaded.wasm
let sessao;

async function baixar(endereco, avisar) {
  const r = await fetch(endereco);
  if (!r.ok) throw new Error(`${endereco}: ${r.status}`);
  const partes = [];
  let recebido = 0;
  for (const leitor = r.body.getReader(); ;) {
    const { done, value } = await leitor.read();
    if (done) break;
    partes.push(value);
    avisar(recebido += value.length);
  }
  return new Uint8Array(await new Blob(partes).arrayBuffer());
}

async function carregar(modelo, avisar) {
  const total = modelo.bytes + MOTOR, andou = [0, 0];
  const conta = (i) => (n) => { andou[i] = n; avisar(Math.min(1, (andou[0] + andou[1]) / total), total); };
  const [pesos, motor] = await Promise.all([
    baixar(new URL(`../modelo/${modelo.arquivo}?v=${modelo.sha256.slice(0, 12)}`, import.meta.url), conta(0)),
    baixar(new URL("../ort/ort-wasm-simd-threaded.wasm", import.meta.url), conta(1)),
  ]);
  if (pesos.length !== modelo.bytes) throw new Error("a rede chegou incompleta");
  ort.env.wasm.wasmBinary = motor.buffer;
  return ort.InferenceSession.create(pesos, { executionProviders: ["wasm"] });
}

/** Carrega uma vez só. Se falhar, a próxima foto tenta de novo. */
export function preparada(modelo, avisar) {
  sessao ??= carregar(modelo, avisar).catch((erro) => { sessao = undefined; throw erro; });
  return sessao;
}

export async function olhar(pronta, cores, lado) {
  const saida = await pronta.run({ foto: new ort.Tensor("float32", cores, [1, 3, lado, lado]) });
  return { notas: saida.notas.data, bicho: saida.bicho.data[0], caoDeFora: saida.cao_de_fora.data[0] };
}
