"""Ensambles sobre probabilidades ya calculadas (Tema 5).

Todas las funciones reciben matrices de probabilidades (n_imágenes × n_clases),
una por modelo. Se ajustan con las predicciones OOF del K-fold (Tema 3) y nunca
con el conjunto de test.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegressionCV

from .utils import SEED

EPS = 1e-15


def nll(probs, y):
    """Log-loss (entropía cruzada): -media de log p(clase correcta). Menor es mejor."""
    p_true = probs[np.arange(len(y)), y]
    return float(-np.log(np.clip(p_true, EPS, 1)).mean())


def soft_voting(prob_list):
    """Promedio simple de las probabilidades de todos los modelos (todos pesan igual)."""
    return np.mean(prob_list, axis=0)


def weighted_voting(prob_list, weights):
    """Promedio ponderado: cada modelo aporta según su peso (los pesos suman 1)."""
    return sum(w * p for w, p in zip(weights, prob_list))


def fit_weights(prob_list, y):
    """Busca los pesos que minimizan la log-loss del promedio ponderado.

    Los pesos se escriben como softmax(z) para que siempre sean positivos y sumen 1;
    Nelder-Mead optimiza z sin necesitar derivadas.
    """
    def softmax(z):
        e = np.exp(z - z.max())          # restar el máximo evita desbordamientos
        return e / e.sum()

    def objetivo(z):
        return nll(weighted_voting(prob_list, softmax(z)), y)

    z = minimize(objetivo, np.zeros(len(prob_list)), method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7}).x
    return softmax(z)


def stacking_features(prob_list):
    """Entrada del meta-modelo: log-probabilidades de todos los modelos concatenadas.

    Se usa el logaritmo porque las probabilidades están casi todas en 0 o 1; en
    escala log las diferencias de confianza (0,99 vs 0,9999) se vuelven visibles.
    """
    return np.hstack([np.log(np.clip(p, 1e-7, 1)) for p in prob_list])


def fit_stacking(prob_list, y, groups, Cs=(0.1, 1, 10, 100)):
    """Meta-modelo de stacking: regresión logística multinomial.

    La regularización C se elige con validación cruzada INTERNA dejando un fold
    fuera (`groups` = número de fold de cada imagen), optimizando la log-loss.
    """
    X = stacking_features(prob_list)
    inner = [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in np.unique(groups)]
    meta = LogisticRegressionCV(Cs=list(Cs), cv=inner, scoring="neg_log_loss",
                                max_iter=5000, random_state=SEED)
    return meta.fit(X, y)


def predict_stacking(meta, prob_list):
    return meta.predict_proba(stacking_features(prob_list))
