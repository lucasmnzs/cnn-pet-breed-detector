// Transforma as notas da rede em uma resposta. É a mesma regra medida no teste, em src/racas/avaliacao/previsao.py.

export function porcentagens(notas, temperatura) {
  const maior = Math.max(...notas), p = Array.from(notas, (n) => Math.exp((n - maior) / temperatura));
  const soma = p.reduce((a, b) => a + b, 0);
  return p.map((x) => x / soma);
}

/** Devolve a decisão ("reconheci", "sem_bicho" ou "duvida") e as três raças mais prováveis. */
export function decidir({ notas, bicho, caoDeFora }, modelo) {
  const { temperatura, bicho: minimoBicho, confianca, outra_raca } = modelo.regra;
  const racas = porcentagens(notas, temperatura).map((chance, i) => ({ ...modelo.racas[i], chance }))
    .sort((a, b) => b.chance - a.chance).slice(0, 3);
  const deFora = racas[0].na_imagenet && caoDeFora >= outra_raca;
  const decisao = bicho < minimoBicho ? "sem_bicho" : racas[0].chance < confianca || deFora ? "duvida" : "reconheci";
  return { decisao, racas };
}
