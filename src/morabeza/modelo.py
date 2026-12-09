"""Laboratório 9 (Sessão 13): previsão de abandono de clientes da Morabeza.

A 1 de julho de 2025, com o que se sabe até essa data, que clientes não vão voltar a comprar
no 2.º semestre? Um cliente «abandonou» se não fez nenhuma compra entre 1 de julho e 31 de dezembro.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CORTE = "2025-07-01"
NUMERICAS = ["recencia", "frequencia", "valor", "compras_ultimos_90d", "antiguidade"]
CATEGORICAS = ["tipo", "ilha"]
SEMENTE = 42


def construir_dataset(vendas: pd.DataFrame, clientes: pd.DataFrame, corte: str = CORTE) -> pd.DataFrame:
    """Uma linha por cliente que comprou antes do corte: variáveis calculadas SÓ com vendas anteriores
    ao corte, e o alvo abandonou (1 se não comprou nada nos 6 meses a seguir ao corte)."""
    corte = pd.Timestamp(corte)
    antes = vendas[vendas["data"] < corte].assign(total=lambda d: d["quantidade"] * d["preco_unitario"])
    depois = vendas[(vendas["data"] >= corte) & (vendas["data"] < corte + pd.DateOffset(months=6))]

    # TODO 1: a partir de «antes» (e só de «antes»!), agrupa por cliente_id e calcula
    #         ultima (data máxima), frequencia (contagem de venda_id) e valor (soma do total).
    #         Depois cria X["recencia"]: dias entre a última compra e o corte (usa .dt.days).
    #         É o RFM da Sessão 12, mas com o corte no lugar da data de referência.
    X = antes.groupby("cliente_id").agg(
        ultima=("data", "max"),
        frequencia=("venda_id", "count"),
        valor=("total", "sum"),
    )
    X["recencia"] = (corte - X["ultima"]).dt.days

    # JÁ FEITO: compras nos 90 dias antes do corte, antiguidade e as colunas tipo e ilha.
    recentes = antes[antes["data"] >= corte - pd.Timedelta(days=90)]
    X["compras_ultimos_90d"] = recentes.groupby("cliente_id").size().reindex(X.index, fill_value=0)
    info = clientes.set_index("cliente_id")
    X["antiguidade"] = (corte - pd.to_datetime(info["data_registo"])).dt.days.reindex(X.index)
    X = X.join(info[CATEGORICAS])

    # TODO 2: o alvo. abandonou = 1 se o cliente NÃO aparece em «depois», 0 se aparece.
    #         Pista: X.index.isin(depois["cliente_id"]) dá True para quem comprou depois;
    #         o ~ troca True e False, e .astype(int) passa a 1 e 0.
    X["abandonou"] = (~X.index.isin(depois["cliente_id"])).astype(int)

    return X[NUMERICAS + CATEGORICAS + ["abandonou"]]


def dividir(dados: pd.DataFrame):
    """Treino (75%) e teste (25%), estratificado pelo alvo, com semente fixa."""
    # TODO 3: separa X (tudo menos abandonou) e y (a coluna abandonou) e devolve diretamente
    #         train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE).
    X = dados.drop(columns="abandonou")
    y = dados["abandonou"]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEMENTE)


def criar_modelo(tipo: str) -> Pipeline:
    """Pipeline pré-processamento + classificador: "logistica", "arvore" ou "floresta"."""
    classificadores = {
        "logistica": LogisticRegression(max_iter=1000),
        "arvore": DecisionTreeClassifier(max_depth=4, random_state=SEMENTE),
        "floresta": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=SEMENTE),
    }
    # TODO 4: prep = ColumnTransformer com StandardScaler nas NUMERICAS e
    #         OneHotEncoder(handle_unknown="ignore") nas CATEGORICAS (como no Laboratório 8).
    #         Devolve Pipeline([("prep", prep), ("modelo", classificadores[tipo])]).
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ]
    )
    return Pipeline([("prep", prep), ("modelo", classificadores[tipo])])


def avaliar(modelo: Pipeline, X_teste: pd.DataFrame, y_teste: pd.Series) -> dict[str, float]:
    """Métricas no conjunto de teste, arredondadas a 3 casas."""
    # TODO 5: previsto = modelo.predict(X_teste); prob = modelo.predict_proba(X_teste)[:, 1].
    #         Devolve um dicionário com as chaves exatidao, precisao, sensibilidade, f1 e auc:
    #         accuracy_score, precision_score (com zero_division=0), recall_score e f1_score usam
    #         previsto; roc_auc_score usa prob. Arredonda cada valor: round(float(v), 3).
    previsto = modelo.predict(X_teste)
    prob = modelo.predict_proba(X_teste)[:, 1]
    return {
        "exatidao": round(float(accuracy_score(y_teste, previsto)), 3),
        "precisao": round(float(precision_score(y_teste, previsto, zero_division=0)), 3),
        "sensibilidade": round(float(recall_score(y_teste, previsto)), 3),
        "f1": round(float(f1_score(y_teste, previsto)), 3),
        "auc": round(float(roc_auc_score(y_teste, prob)), 3),
    }


def validacao_cruzada(modelo: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """AUC média numa validação cruzada estratificada de 5 partes."""
    # TODO 6: cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE);
    #         notas = cross_val_score(modelo, X, y, cv=cv, scoring="roc_auc").
    #         Devolve a média arredondada a 3 casas: round(float(notas.mean()), 3).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    notas = cross_val_score(modelo, X, y, cv=cv, scoring="roc_auc")
    return round(float(notas.mean()), 3)


def guardar(modelo: Pipeline, caminho: str) -> None:
    """Grava o Pipeline inteiro (pré-processamento e modelo) num ficheiro."""
    # TODO 7: joblib.dump(modelo, caminho)
    joblib.dump(modelo, caminho)


def carregar(caminho: str) -> Pipeline:
    """Lê um Pipeline gravado com guardar."""
    # TODO 8: devolve joblib.load(caminho)
    return joblib.load(caminho)


# ---------------------------------------------------------------- Extensão (opcional)

def ajustar_floresta(X: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, dict]:
    """Procura em grelha de max_depth e min_samples_leaf da floresta, com AUC em validação cruzada."""
    # EXTENSÃO: grelha = {"modelo__max_depth": [3, 5, None], "modelo__min_samples_leaf": [1, 3, 10]}
    #           procura = GridSearchCV(criar_modelo("floresta"), grelha, cv=..., scoring="roc_auc").fit(X, y)
    #           (usa o mesmo StratifiedKFold da validacao_cruzada). Devolve (procura.best_estimator_, procura.best_params_).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    grelha = {
        "modelo__max_depth": [3, 5, None],
        "modelo__min_samples_leaf": [1, 3, 10],
    }
    procura = GridSearchCV(
        criar_modelo("floresta"),
        grelha,
        cv=cv,
        scoring="roc_auc",
    ).fit(X, y)
    return procura.best_estimator_, procura.best_params_


