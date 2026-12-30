import { NOMES } from "./nomes.js";
import { abrir, preparar } from "./preparo.js";
import { MOTOR, olhar, preparada } from "./rede.js";
import { decidir } from "./regra.js";

const $ = (id) => document.getElementById(id);
const pct = (x, casas = 0) => `${(100 * x).toFixed(casas).replace(".", ",")}%`;
const mb = (x) => `${Math.round(x / 1e6)} MB`;
const modelo = await (await fetch("modelo/modelo.json")).json();
let vez = 0;

function mostrar(id) {
  for (const parte of ["inicio", "espera", "resposta"]) $(parte).hidden = parte !== id;
}

function responder(titulo, explica, racas = [], incerto = false, tempo = "") {
  $("titulo").textContent = titulo;
  $("explica").textContent = explica;
  $("tempo").textContent = tempo;
  $("racas").classList.toggle("incerto", incerto);
  $("racas").replaceChildren(...racas.map(({ id, chance }) => {
    const li = document.createElement("li"), nome = document.createElement("div");
    nome.className = "nome";
    for (const texto of [NOMES[id], chance < 0.01 ? "menos de 1%" : pct(chance)]) {
      const parte = document.createElement("span");
      parte.textContent = texto;
      nome.append(parte);
    }
    const espaco = "http://www.w3.org/2000/svg", trilho = document.createElementNS(espaco, "svg"), cheio = document.createElementNS(espaco, "rect");
    trilho.setAttribute("class", "trilho");
    trilho.setAttribute("aria-hidden", "true");
    cheio.setAttribute("width", `${100 * chance}%`);
    cheio.setAttribute("height", "100%");
    trilho.append(cheio);
    li.append(nome, trilho);
    return li;
  }));
  mostrar("resposta");
  $("resposta").focus({ preventScroll: true });
  $("resposta").scrollIntoView({ block: "nearest" });
}

async function analisar(arquivo) {
  const minha = ++vez;
  let imagem;
  try {
    imagem = await abrir(arquivo, $("foto"));
  } catch {
    if (minha === vez) responder("Não consegui abrir essa foto", "Tente um arquivo JPG, PNG ou WebP. Fotos HEIC, de alguns iPhones, precisam ser convertidas antes.");
    return;
  }
  $("foto").hidden = false;
  $("mascote").hidden = true;
  $("escolher").textContent = "Trocar a foto";
  $("dica").hidden = true;
  $("passo").textContent = "Baixando a rede";
  mostrar("espera");
  try {
    const pronta = await preparada(modelo, (parte, total) => {
      $("barra").value = parte;
      $("quanto").textContent = parte < 1 ? `${mb(parte * total)} de ${mb(total)}. Só na primeira vez.` : "Preparando.";
    });
    if (minha !== vez) return;
    $("passo").textContent = "Olhando a foto";
    $("quanto").textContent = "";
    $("barra").removeAttribute("value");
    await new Promise((feito) => setTimeout(feito, 30)); // deixa a tela se atualizar antes da conta
    const inicio = performance.now();
    const cores = preparar(imagem.data, imagem.width, imagem.height, modelo.lado, modelo.menor_lado);
    const { decisao, racas } = decidir(await olhar(pronta, cores, modelo.lado), modelo);
    if (minha !== vez) return;
    const tempo = `A rede levou ${Math.max(1, Math.round(performance.now() - inicio)).toLocaleString("pt-BR")} milésimos de segundo no seu aparelho.`;
    if (decisao === "reconheci") responder(`Parece ${NOMES[racas[0].id]}`, `Confiança de ${pct(racas[0].chance)}. As três raças mais prováveis:`, racas, false, tempo);
    else if (decisao === "sem_bicho") responder("Não vi um cão ou gato", "Tente uma foto mais de perto, com o bicho no meio.", [], false, tempo);
    else responder("Não reconheci com segurança", "Pode ser uma raça fora da lista, uma mistura ou uma foto difícil. O mais parecido, sem certeza:", racas, true, tempo);
  } catch (erro) {
    console.error(erro);
    if (minha === vez) responder("Não consegui rodar a rede", "Confira a internet e escolha a foto de novo. Se continuar, tente outro navegador, atualizado.");
  }
}

$("arquivo").addEventListener("change", (e) => {
  if (e.target.files[0]) analisar(e.target.files[0]);
  e.target.value = ""; // permite escolher a mesma foto outra vez
});
for (const tipo of ["dragenter", "dragover", "dragleave", "drop"])
  document.addEventListener(tipo, (e) => {
    e.preventDefault();
    $("soltar").classList.toggle("em-cima", tipo === "dragenter" || tipo === "dragover");
    if (tipo === "drop" && e.dataTransfer.files[0]) analisar(e.dataTransfer.files[0]);
  });
document.addEventListener("paste", (e) => { if (e.clipboardData.files[0]) analisar(e.clipboardData.files[0]); });

$("tamanho").textContent = mb(modelo.bytes + MOTOR);
for (const [lista, especie] of [["gatos", "gato"], ["caes", "cao"]])
  $(lista).replaceChildren(...modelo.racas.filter((r) => r.especie === especie).map((r) => NOMES[r.id]).sort((a, b) => a.localeCompare(b, "pt-BR"))
    .map((nome) => Object.assign(document.createElement("li"), { textContent: nome })));
$("numeros").replaceChildren(...[
  [pct(modelo.teste.acerto, 1), `de acerto na primeira resposta, em ${modelo.teste.fotos.toLocaleString("pt-BR")} fotos`],
  [pct(modelo.teste.acerto_entre_3, 1), "das vezes a raça certa está entre as três primeiras"],
  [pct(modelo.teste.acerto_nas_respondidas, 1), `de acerto com o "não reconheci" ligado, que responde ${pct(modelo.teste.respondidas, 1)} das fotos`],
].map(([valor, texto]) => {
  const bloco = document.createElement("div");
  bloco.append(Object.assign(document.createElement("dt"), { textContent: texto }), Object.assign(document.createElement("dd"), { textContent: valor }));
  return bloco;
}));
