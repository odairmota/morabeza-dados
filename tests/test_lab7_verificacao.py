"""Lab 7 · VERIFICAÇÃO (não alteres este ficheiro).

    pytest tests/test_lab7_verificacao.py -v
"""
import pytest
import numpy as np

# 1. Teste de erro para preço zero ou negativo na margem
def test_margem_preco_zero_da_erro(regras):
    with pytest.raises(ValueError):
        regras.margem(0, 10)
    with pytest.raises(ValueError):
        regras.margem(-5, 10)

# 2. Teste da classe do cliente com valores normais e de fronteira
@pytest.mark.parametrize("faturacao, classe_esperada", [
    (50_000, "Bronze"),
    (99_999, "Bronze"),      # Fronteira superior Bronze
    (100_000, "Prata"),      # Fronteira inferior Prata
    (250_000, "Prata"),
    (499_999, "Prata"),      # Fronteira superior Prata
    (500_000, "Ouro"),       # Fronteira inferior Ouro
    (1_000_000, "Ouro"),
])
def test_classe_cliente(regras, faturacao, classe_esperada):
    assert regras.classe_cliente(faturacao) == classe_esperada

# 3. Teste de erro para faturação negativa
def test_classe_negativa_da_erro(regras):
    with pytest.raises(ValueError):
        regras.classe_cliente(-1)

# 4. Teste de desconto com parametrize (cobrindo os escalões e o teto máximo de 0.12)
@pytest.mark.parametrize("quantidade, classe, desconto_esperado", [
    (5, "Bronze", 0.0),       # < 10
    (10, "Bronze", 0.05),     # 10 a 49
    (50, "Bronze", 0.10),     # >= 50
    (10, "Ouro", 0.10),       # 0.05 + 0.05 Ouro
    (50, "Ouro", 0.12),       # Max limit 0.12 (0.10 + 0.05 seria 0.15, mas limita a 0.12)
])
def test_desconto(regras, quantidade, classe, desconto_esperado):
    assert np.isclose(regras.desconto(quantidade, classe), desconto_esperado)