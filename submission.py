import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from common import FEATURES, MODELS, fit_stretch, load, qwk, stretch

def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="ebm")
    ap.add_argument("--features", choices=list(FEATURES), default="alcohol")
    ap.add_argument("--data", type=Path, default=root/ "data")
    ap.add_argument("--out", type=Path, default=root / "outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    name = f"{args.model}_{args.features}"

    X,y = load(args.data/"train.csv")
    X_test, ids = load(args.data/"test.csv")
    y = y.to_numpy()
    labels = np.unique(y)
    cols = FEATURES[args.features](X.columns)

    preds = np.load(args.out/f"preds_{name}.npy").ravel()
    y_true = np.tile(y,len(preds)//len(y))
    k,center = fit_stretch(preds,y_true,labels)
    print(f"Stretch Check: k={k:.2f}, center={center:.4f}, oof_qwk={qwk(y_true,stretch(preds,k,center,labels)):.4f}")

    model = MODELS[args.model](args.seed).fit(X[cols],y)
    preds = model.predict(X_test[cols])
    stretched = stretch(preds,k,center,labels)
    print(f"Submission Check: rows={len(stretched)}, grades={pd.Series(stretched).value_counts().sort_index().to_dict()}")
    df = pd.DataFrame(
        {
            "id": ids,
            "quality":stretched
        }
    )
    df.to_csv(args.out/f"submission_{name}.csv",index=False)
    with open(args.out / f"model_{name}.pkl","wb") as file:
        pickle.dump({'model':model,'k':k,'center':center,'labels':labels}, file)
    
if __name__ == "__main__":
    main()