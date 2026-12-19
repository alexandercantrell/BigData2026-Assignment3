import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from common import FEATURES, MODELS, fit_stretch, load, qwk, stretch

def fit(model,X,y,w):
    if w is None:
        return model.fit(X,y)
    if hasattr(model,"steps"):
        return model.fit(X,y,**{f"{model.steps[-1][0]}__sample_weight":w})
    return model.fit(X,y,sample_weight=w)


def train_test(model,X,y,folds,n_folds,weights=None):
    preds = np.zeros((len(folds)//n_folds,len(y)))
    for i, (train,val) in enumerate(folds):
        w = None if weights is None else weights[train]
        preds[i//n_folds,val] = fit(model(),X.iloc[train],y[train],w).predict(X.iloc[val])
    return preds


def score(y_preds,y_true,folds,n_folds):
    labels = np.unique(y_true)
    rounded = []
    stretched = []
    for i, (train, val) in enumerate(folds):
        y_pred = y_preds[i//n_folds]
        k, center = fit_stretch(y_pred[train],y_true[train],labels)
        rounded.append(qwk(y_true[val],stretch(y_pred[val],1.0,0.0,labels)))
        stretched.append(qwk(y_true[val],stretch(y_pred[val],k,center,labels)))
    return np.mean(rounded), np.mean(stretched), np.std(stretched)




def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--features",nargs="+",choices=list(FEATURES),default=list(FEATURES))
    ap.add_argument("--data",type=Path,default=root/"data")
    ap.add_argument("--out",type=Path,default=root/"outputs")
    ap.add_argument("--folds",type=int,default=5)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--weights",choices=["none","sqrt","balanced"],default="none")
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)

    X,y = load(args.data/"train.csv")
    y = y.to_numpy()
    folds = list(RepeatedStratifiedKFold(n_splits=args.folds,n_repeats=args.repeats,random_state=args.seed).split(X,y))
    labels, counts = np.unique(y,return_counts=True)
    power = {"none":0.0,"sqrt":0.5,"balanced":1.0}[args.weights]
    weights = None if args.weights=="none" else (len(y)/(len(labels)*counts[np.searchsorted(labels,y)]))**power
    suffix = "" if args.weights=="none" else f"_{args.weights}"
    if weights is not None:
        print(f"Weights Check: {args.weights}, {dict(zip(labels.tolist(),np.round((len(y)/(len(labels)*counts))**power,2).tolist()))}")

    for model in args.models:
        for feat_set in args.features:
            preds = train_test(lambda: MODELS[model](args.seed), X[FEATURES[feat_set](X.columns)],y,folds,args.folds,weights)
            np.save(args.out/f"preds_{model}_{feat_set}{suffix}.npy", preds)
            rounded, stretched, sd = score(preds,y,folds,args.folds)
            print(f"{model} {feat_set}{suffix}: rounded {rounded:.4f}, stretched {stretched:.4f} +/- {sd:.4f}", flush=True)
            res = args.out / f"results{suffix}.csv"
            pd.DataFrame([{"model": model, "features": feat_set, "rounded": rounded, "stretched": stretched, "sd": sd}]).to_csv(
                res, mode="a", header=not res.exists(), index=False, float_format="%.4f")


if __name__ == "__main__":
    main()