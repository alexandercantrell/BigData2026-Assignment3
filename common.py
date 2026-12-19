import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score

from interpret.glassbox import ExplainableBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

MODELS = {
    "linear": lambda seed: make_pipeline(StandardScaler(), LinearRegression()),
    "tree": lambda seed: DecisionTreeRegressor(max_depth=3,min_samples_leaf=50,random_state=seed),
    "lightgbm": lambda seed: LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, verbose=-1, random_state=seed),
    "ebm": lambda seed: ExplainableBoostingRegressor(interactions=0, random_state=seed, n_jobs=-1),
    "mlp": lambda seed: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256, max_iter=300, early_stopping=True, validation_fraction=0.15, n_iter_no_change=15, random_state=seed)),
}

FEATURES = {
    "all": lambda cols: list(cols),
    "alcohol": lambda cols: ["alcohol"],
    "no_alcohol": lambda cols: [c for c in cols if c!="alcohol"]
}


def load(path):
    data = pd.read_csv(path)
    if 'quality' in data.columns:
        q = data['quality']
        if not ((q%1.0)==0.0).all():
            raise ValueError()
        return data.drop(columns=['id','quality']),q.astype(int)
    return data.drop(columns=['id']), data['id']


def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights='quadratic')


def stretch(scores, k, center, labels):
    return np.clip(np.rint(center + k * (scores - center)),labels[0],labels[-1]).astype(int)

def fit_stretch(scores, y, labels, k_max=8.0, k_step=0.05):
    center = np.mean(scores)
    ks = np.arange(1.0, k_max+1e-8, k_step)
    best_k = max(ks, key=lambda k: qwk(y, stretch(scores, k, center, labels)))
    return float(best_k), float(center)
