"""Testes rápidos. Os que precisam das fotos ou do modelo treinado são pulados quando esses arquivos não existem."""
import json
import re
import unittest

import numpy as np

from racas.arquivos import ler_csv, resumo
from racas.avaliacao import medidas as m
from racas.avaliacao.previsao import NA_IMAGENET, cao_de_fora, responde
from racas.config import CONFIG, FOTOS, LISTAS, MODELOS, RAIZ, RESULTADOS
from racas.dados.listas import nomes_das_racas

SITE = RAIZ / "site"


def lista(nome):
    return {x["foto"] for x in ler_csv(LISTAS / f"{nome}.csv")}


class Listas(unittest.TestCase):
    def test_nenhuma_foto_em_duas_partes(self):
        treino, validacao, teste = lista("treino"), lista("validacao"), lista("teste")
        self.assertEqual((len(treino), len(validacao), len(teste)), (2887, 724, 3669))
        self.assertFalse(treino & validacao or treino & teste or validacao & teste)

    def test_nenhum_par_parecido_dividido(self):
        parte = {f: p for p in ("treino", "validacao", "teste") for f in lista(p)}
        for x in ler_csv(LISTAS / "parecidas.csv"):
            a, b = parte.get(x["foto_a"]), parte.get(x["foto_b"])
            self.assertTrue(a is None or b is None or a == b, x)

    def test_autor_das_fotos_de_fora_fica_em_uma_metade_so(self):
        metades = {}
        for x in ler_csv(LISTAS / "externas.csv"):
            self.assertTrue(x["autor"] and x["licenca"] and x["pagina"].startswith("https://"))
            metades.setdefault((x["grupo"], x["autor"]), set()).add(x["parte"])
        self.assertEqual({len(v) for v in metades.values()}, {1})


class Medidas(unittest.TestCase):
    def test_porcentagens_somam_um_e_mantem_a_ordem(self):
        notas = np.array([[1.0, 3.0, 2.0], [900.0, 0.0, -900.0]])
        for t in (0.5, 1.0, 3.0):
            p = m.porcentagens(notas, t)
            np.testing.assert_allclose(p.sum(1), 1)
            self.assertEqual(p.argmax(1).tolist(), [1, 0])

    def test_mcnemar_contra_valor_conhecido(self):
        a = np.array([1] * 8 + [0] * 2 + [1] * 5, bool)
        b = np.array([0] * 8 + [1] * 2 + [1] * 5, bool)
        so_a, so_b, p = m.mcnemar(a, b)
        self.assertEqual((so_a, so_b), (8, 2))
        self.assertAlmostEqual(p, 0.109375)  # binomial exata: 2 * (1 + 10 + 45) / 1024
        self.assertEqual(m.mcnemar(a, a), (0, 0, 1.0))

    def test_wilson_contra_valor_conhecido(self):
        np.testing.assert_allclose(m.wilson(5, 10), (0.2366, 0.7634), atol=1e-4)
        self.assertGreater(m.wilson(20, 20)[0], 0.8)

    def test_calibracao_perfeita_da_zero(self):
        certo = np.array([1, 0] * 50, float)
        self.assertAlmostEqual(m.erro_de_calibracao(np.full(100, 0.5), certo), 0)

    def test_acerto_entre_as_primeiras(self):
        notas = np.array([[3, 2, 1], [1, 2, 3]])
        self.assertEqual(m.acertou(notas, [1, 0]).tolist(), [False, False])
        self.assertEqual(m.acertou(notas, [1, 0], 2).tolist(), [True, False])


class Regra(unittest.TestCase):
    def test_cada_corte_recusa_sozinho(self):
        certa, fraca = np.full((1, 37), 0.0), np.zeros((1, 37))
        certa[0, 0] = 20
        um = np.array([1.0])
        self.assertTrue(responde(certa, um, um * 0)[0])
        self.assertFalse(responde(fraca, um, um * 0)[0])
        self.assertFalse(responde(certa, um * 0.09, um * 0)[0])
        self.assertFalse(responde(certa, um, um * 0.5)[0])

    def test_racas_da_imagenet(self):
        self.assertTrue(set(NA_IMAGENET) <= set(nomes_das_racas()))
        self.assertEqual(len(cao_de_fora()), 118 - len({n for v in NA_IMAGENET.values() for n in v}))


class Site(unittest.TestCase):
    def setUp(self):
        self.modelo = json.loads((SITE / "modelo" / "modelo.json").read_text(encoding="utf-8"))

    def test_modelo_json_combina_com_o_projeto(self):
        self.assertEqual(self.modelo["regra"], CONFIG["recusa"])
        self.assertEqual([r["id"] for r in self.modelo["racas"]], nomes_das_racas())
        teste = json.loads((RESULTADOS / "teste-resumo.json").read_text(encoding="utf-8"))
        self.assertEqual(self.modelo["teste"]["acerto"], teste["acerto"]["valor"])

    def test_rede_e_a_mesma_do_contrato(self):
        self.assertEqual(resumo(SITE / "modelo" / self.modelo["arquivo"]), self.modelo["sha256"])

    def test_arquivos_cabem_na_hospedagem_gratuita(self):
        for a in SITE.rglob("*"):
            self.assertLess(a.stat().st_size, 25 * 1024 * 1024, a.name)

    def test_tamanho_do_motor_na_tela(self):
        motor = int(re.search(r"MOTOR = (\d+)", (SITE / "js" / "rede.js").read_text(encoding="utf-8"))[1])
        self.assertEqual(motor, (SITE / "ort" / "ort-wasm-simd-threaded.wasm").stat().st_size)

    def test_nada_e_carregado_de_fora(self):
        for a in [*SITE.glob("*.html"), *SITE.glob("*.css"), *SITE.glob("js/*.js")]:
            self.assertNotRegex(a.read_text(encoding="utf-8"), r"""(src=|url\(|import .*|fetch\()["']?https?://""", a.name)

    def test_seguranca_so_permite_o_proprio_site(self):
        self.assertIn("connect-src 'self'", (SITE / "_headers").read_text(encoding="utf-8"))


class ResultadosGuardados(unittest.TestCase):
    def test_numeros_do_readme_vem_dos_resultados(self):
        texto = (RAIZ / "README.md").read_text(encoding="utf-8")
        r = json.loads((RESULTADOS / "teste-resumo.json").read_text(encoding="utf-8"))
        for x in (r["acerto"], r["acerto_entre_3"], r["regra"]["respondidas"], r["regra"]["acerto_nas_respondidas"]):
            self.assertIn(f"{100 * x['valor']:.1f}%".replace(".", ","), texto)

    @unittest.skipUnless((MODELOS / "simples-efficientnet.pt").exists() and FOTOS.exists(), "precisa das fotos e do modelo")
    def test_modelo_repete_as_previsoes(self):
        from racas.avaliacao.previsao import prever
        z = np.load(RESULTADOS / "previsoes-validacao.npz")
        np.testing.assert_allclose(prever([str(f) for f in z["fotos"][:32]])[0], z["notas"][:32], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
