"""Testes do Laboratório 9 (Sessão 13). Corre: pytest tests/test_s09_modelo.py -v"""
from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from morabeza import modelo as m

PASTA = Path(__file__).parent.parent / "data" / "tabelas"


@pytest.fixture(scope="module")
def tabelas():
    return (pd.read_csv(PASTA / "vendas.csv", parse_dates=["data"]), pd.read_csv(PASTA / "clientes.csv"))


@pytest.fixture(scope="module")
def dados(tabelas):
    return m.construir_dataset(*tabelas)


@pytest.fixture(scope="module")
def divisao(dados):
    return m.dividir(dados)


def test_construir_dataset(dados):
    assert dados.shape == (477, 8)
    assert list(dados.columns) == m.NUMERICAS + m.CATEGORICAS + ["abandonou"]
    assert dados["abandonou"].sum() == 64, "64 clientes não voltaram a comprar no 2.º semestre"
    assert dados["compras_ultimos_90d"].min() == 0


def test_sem_fuga_de_informacao(tabelas, dados):
    vendas, clientes = tabelas
    so_passado = m.construir_dataset(vendas[vendas["data"] < m.CORTE], clientes)
    pd.testing.assert_frame_equal(so_passado.drop(columns="abandonou"), dados.drop(columns="abandonou"),
                                  obj="as variáveis não podem usar vendas depois do corte")


def test_dividir(divisao):
    X_treino, X_teste, y_treino, y_teste = divisao
    assert (len(X_treino), len(X_teste)) == (357, 120)
    assert "abandonou" not in X_treino.columns
    assert y_teste.sum() == 16, "a divisão tem de ser estratificada"


@pytest.mark.parametrize("tipo", ["logistica", "arvore", "floresta"])
def test_criar_modelo(tipo, divisao):
    modelo = m.criar_modelo(tipo)
    assert isinstance(modelo, Pipeline) and list(modelo.named_steps) == ["prep", "modelo"]
    X_treino, _, y_treino, _ = divisao
    modelo.fit(X_treino, y_treino)


def test_avaliar(divisao):
    X_treino, X_teste, y_treino, y_teste = divisao
    metricas = m.avaliar(m.criar_modelo("floresta").fit(X_treino, y_treino), X_teste, y_teste)
    assert set(metricas) == {"exatidao", "precisao", "sensibilidade", "f1", "auc"}
    assert metricas["auc"] == pytest.approx(0.943, abs=0.03)
    logistica = m.avaliar(m.criar_modelo("logistica").fit(X_treino, y_treino), X_teste, y_teste)
    assert logistica == {"exatidao": 0.925, "precisao": 0.818, "sensibilidade": 0.562, "f1": 0.667, "auc": 0.88}


def test_validacao_cruzada(divisao):
    X_treino, _, y_treino, _ = divisao
    assert m.validacao_cruzada(m.criar_modelo("logistica"), X_treino, y_treino) == pytest.approx(0.847, abs=0.01)


def test_guardar_e_carregar(divisao, tmp_path):
    X_treino, X_teste, y_treino, _ = divisao
    modelo = m.criar_modelo("arvore").fit(X_treino, y_treino)
    m.guardar(modelo, str(tmp_path / "modelo.joblib"))
    copia = m.carregar(str(tmp_path / "modelo.joblib"))
    assert (copia.predict(X_teste) == modelo.predict(X_teste)).all()


# ---------------------------------------------------------------- Extensão (aparece SKIPPED se por fazer)

def test_extensao_ajustar_floresta(divisao):
    X_treino, X_teste, y_treino, y_teste = divisao
    try:
        melhor, parametros = m.ajustar_floresta(X_treino, y_treino)
    except NotImplementedError:
        pytest.skip("extensão por fazer")
    assert set(parametros) == {"modelo__max_depth", "modelo__min_samples_leaf"}
    assert m.avaliar(melhor, X_teste, y_teste)["auc"] > 0.9
