import argparse
import pickle
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from common import MODELS, load, stretch, fit_stretch


def plot_case(model,X,X_val,y_val,i,k,center,labels,path):
    intercept = model.intercept_
    terms = pd.Series(model.eval_terms(X_val.iloc[[i]])[0],index=model.term_names_)
    score = intercept + terms.sum()
    pred = stretch(np.array([score]),k,center,labels)[0]
    top = list(pd.Series(model.term_importances(),index=model.term_names_).sort_values(ascending=False).index[:4])
    colors = dict(zip(top,['red','blue','green','orange']))
    fig, (ax,bx) = plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={'width_ratios':[1.5,1]})
    for feature in top[::-1]:
        data = model.explain_global().data(model.term_names_.index(feature))
        ranks = np.sort(X[feature].to_numpy())
        percentile = lambda v: 100*np.searchsorted(ranks,v,side='right')/len(ranks)
        ax.step(percentile(np.asarray(data['names'],dtype=float)[:-1]),data['scores'],where='post',color=colors[feature],lw=1.6,label=feature.title())
        ax.plot(percentile(X_val[feature].iloc[i]),terms[feature],'o',ms=6,color=colors[feature])
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1],names[::-1],fontsize=7,loc='upper left')
    ax.axhline(0,color='black',lw=0.6)
    ax.set_xlim(0,100)
    ax.set(title="Learned Curves (Dots = This Wine)", xlabel="Feature Value (Percentile in Training Data)", ylabel="Contribution")
    rest = len(terms)-len(top)
    bars = pd.concat([pd.Series({f'Other {rest} (Sum)':terms.drop(top).sum()}),terms[top[::-1]].rename(str.title)])
    bx.barh(bars.index,bars.values,color=[colors.get(f.lower(),'lightgray') for f in bars.index])
    bx.axvline(0,color='black',lw=0.6)
    bx.tick_params(labelsize=8)
    bx.set_title(f"Contributions (Top 4 + Other {rest})\n{intercept:.2f} + {terms.sum():.2f} = Score {score:.2f} → Predicted {pred}", fontsize=10)
    bx.set_xlabel("Contribution")
    fig.suptitle(f"Wine #{X_val.index[i]}: Ground Truth {y_val[i]}, Predicted {pred}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path,dpi=200)
    print(f'Case Check: wine={X_val.index[i]}, true={y_val[i]}, alcohol={terms["alcohol"]:+.4f}, others={terms.drop("alcohol").sum():+.4f}, alcohol_share={abs(terms["alcohol"])/terms.abs().sum():.1%}, score={score:.3f}, pred={pred}')


def plot_curve(model,X,k,center,labels,path):
    intercept = model.intercept_
    data = model.explain_global().data(0)
    edges, curve = np.asarray(data['names'],dtype=float), np.asarray(data['scores'])
    bounds = center + (labels[:-1]+0.5-center)/k - intercept
    fig, ax = plt.subplots(figsize=(7,2.8))
    ax.step(edges[:-1],curve,where='post',color='red',lw=1.6)
    for bound, low, high in zip(bounds,labels[:-1],labels[1:]):
        ax.axhline(bound,color='gray',ls=':',lw=0.8)
        ax.text(1.01,bound,f'{low}|{high}',va='center',fontsize=8,color='gray',transform=ax.get_yaxis_transform())
    ax.axhline(0,color='black',lw=0.6)
    ax.set_xlim(np.percentile(X['alcohol'],0.5),np.percentile(X['alcohol'],99.5))
    ax.set(title="Learned Alcohol Curve (Dotted = Grade Boundaries)", xlabel="Alcohol (%)", ylabel="Contribution")
    fig.tight_layout()
    fig.savefig(path,dpi=200)
    grid = np.round(np.arange(8.5,14.05,0.1),1)
    grades = stretch(intercept+model.eval_terms(pd.DataFrame({'alcohol':grid}))[:,0],k,center,labels)
    changes = [f'{grades[j-1]}->{grades[j]} at {grid[j]}%' for j in range(1,len(grid)) if grades[j]!=grades[j-1]]
    print(f'Curve Check: intercept={intercept:.4f}, k={k:.2f}, center={center:.4f}, min={curve.min():+.3f}, max={curve.max():+.3f}')
    print(f'Boundary Check: {", ".join(f"{low}|{high}={b:+.3f}" for b, low, high in zip(bounds,labels[:-1],labels[1:]))}')
    print(f'Grade Check: {", ".join(changes)}, under 10%={np.mean(X["alcohol"]<10):.1%}, over 12.9%={np.mean(X["alcohol"]>=12.9):.2%}')


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=root/'data')
    ap.add_argument('--out', type=Path, default=root/'outputs')
    ap.add_argument('--fig', type=Path, default=root/'figures')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    X,y = load(args.data/'train.csv')
    y = y.to_numpy()

    train, val = next(RepeatedStratifiedKFold(n_splits=5,n_repeats=1,random_state=args.seed).split(X,y))
    labels = np.unique(y)
    oof_preds = np.load(args.out/'preds_ebm_all.npy')[0]
    k, center = fit_stretch(oof_preds[train],y[train],labels)
    print(f'Stretch Check: k={k:.2f}, center={center:.4f}')
    model = MODELS['ebm'](args.seed).fit(X.iloc[train],y[train])
    X_val, y_val = X.iloc[val], y[val]
    scores = model.predict(X_val)
    preds = stretch(scores,k,center,labels)
    print(f'Held-Out Check: exact={np.mean(preds==y_val):.3f}, grades={pd.Series(preds).value_counts().sort_index().to_dict()}')
    worst = np.lexsort((-scores,-np.abs(y_val-preds)))[0]
    plot_case(model,X,X_val,y_val,worst,k,center,labels,args.fig/'ebm_case.png')

    saved = pickle.load(open(args.out/'model_ebm_alcohol.pkl','rb'))
    plot_curve(saved['model'],X,saved['k'],saved['center'],saved['labels'],args.fig/'ebm_curve.png')

if __name__ == '__main__':
    main()
