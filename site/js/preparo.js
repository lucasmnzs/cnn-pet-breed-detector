// Deixa a foto igual à do treino: quadrado do meio, reduzido, sem a borda.
// A redução repete a conta da biblioteca Pillow. A redução pronta do navegador daria cores um pouco diferentes.

function pesos(entrada, inicio, trecho, saida) {
  const escala = trecho / saida, largura = Math.max(1, escala), lista = [];
  for (let i = 0; i < saida; i++) {
    const centro = inicio + (i + 0.5) * escala;
    const de = Math.max(0, Math.trunc(centro - largura + 0.5)), ate = Math.min(entrada, Math.trunc(centro + largura + 0.5));
    const p = new Float64Array(ate - de);
    let soma = 0;
    for (let k = 0; k < p.length; k++) soma += p[k] = Math.max(0, 1 - Math.abs((k + de - centro + 0.5) / largura));
    for (let k = 0; k < p.length; k++) p[k] /= soma;
    lista.push({ de, p });
  }
  return lista;
}

/** Recebe pontos RGBA e devolve as cores de 0 a 255, separadas em vermelho, verde e azul. */
export function preparar(pontos, larg, alt, lado = 224, menor = 256) {
  const q = Math.min(larg, alt), borda = (menor - lado) / 2;
  const colunas = pesos(larg, (larg - q) / 2, q, menor).slice(borda, borda + lado);
  const linhas = pesos(alt, (alt - q) / 2, q, menor).slice(borda, borda + lado);
  const primeira = linhas[0].de, ultima = linhas[lado - 1].de + linhas[lado - 1].p.length;
  const meio = new Uint8ClampedArray((ultima - primeira) * lado * 3), saida = new Float32Array(3 * lado * lado);
  for (let y = primeira; y < ultima; y++)
    for (let x = 0; x < lado; x++) {
      const { de, p } = colunas[x];
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < p.length; k++) s += p[k] * pontos[(y * larg + de + k) * 4 + c];
        meio[((y - primeira) * lado + x) * 3 + c] = Math.floor(s + 0.5);
      }
    }
  for (let y = 0; y < lado; y++) {
    const { de, p } = linhas[y];
    for (let x = 0; x < lado; x++)
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < p.length; k++) s += p[k] * meio[((de + k - primeira) * lado + x) * 3 + c];
        saida[c * lado * lado + y * lado + x] = Math.min(255, Math.floor(s + 0.5));
      }
  }
  return saida;
}

const MAIOR = 1600; // fotos de celular são reduzidas antes, para não faltar memória

/** Abre o arquivo e o desenha na tela, já de pé. */
export async function abrir(arquivo, tela) {
  const foto = await createImageBitmap(arquivo, { colorSpaceConversion: "none" });
  const escala = Math.min(1, MAIOR / Math.max(foto.width, foto.height));
  tela.width = Math.max(1, Math.round(foto.width * escala));
  tela.height = Math.max(1, Math.round(foto.height * escala));
  const pincel = tela.getContext("2d", { willReadFrequently: true });
  pincel.fillStyle = "#fff";
  pincel.fillRect(0, 0, tela.width, tela.height);
  pincel.imageSmoothingQuality = "high";
  pincel.drawImage(foto, 0, 0, tela.width, tela.height);
  foto.close();
  return pincel.getImageData(0, 0, tela.width, tela.height);
}
