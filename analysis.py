import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import cross_val_score
from common import load


def check_clean(X,X_test,y,seed):
    missing = X.isna().sum().sum() + X_test.isna().sum().sum()
    duplicates = X.duplicated().sum() + X_test.duplicated().sum()
    grades = y.value_counts().sort_index()
    ks = max(ks_2samp(X[f],X_test[f]).statistic for f in X.columns)
    is_test = [0]*len(X) + [1]*len(X_test)
    aux = cross_val_score(LGBMClassifier(verbose=-1,random_state=seed), pd.concat([X,X_test]), is_test, scoring='roc_auc', cv=5)
    print(f'Cleanliness Check: missing={missing}, duplicates={duplicates}')
    print(f'Grade Distribution Check: {", ".join(f"{k}:{v/len(y):.2%}" for k, v in grades.items())}')
    print(f'Train/Test Distribution Check: ks={ks:.3f}, auc={aux.mean():.4f}')

def check_features(X,y,seed):
    mutual = mutual_info_classif(X,y,random_state=seed)
    X_corr_y = X.corrwith(y, method='spearman')
    df = pd.DataFrame({'mutual':mutual,'corr':X_corr_y}).sort_values('mutual',ascending=False)
    for f in df.index:
        print(f'{f}: mutual={df.loc[f,"mutual"]:.4f}, corr={df.loc[f,"corr"]:.4f}')
    print(f'Grades at alcohol 12.4-12.6: {y[(X.alcohol>=12.4)&(X.alcohol<=12.6)].value_counts().sort_index().to_dict()}')
    return df

def plot(X,y,df,path):
    counts = y.value_counts().sort_index()
    df = df.reindex(df['corr'].abs().sort_values(ascending=False).index)
    fig, (a,b,c) = plt.subplots(1,3,figsize=(13,3.6))
    a.bar(counts.index.astype(str), counts.values, color='red')
    a.set(title="Grade Distribution (train)", xlabel="Quality Grade", ylabel="# Wines")
    
    b.barh(df.index[::-1],df['corr'][::-1],color=['red' if v>0 else 'blue' for v in df['corr'][::-1]])
    b.set(title = "Spearman Correlation with Quality Grade", xlabel="Spearman Correlation", ylabel="Feature")

    c.boxplot([X.alcohol[y==q] for q in counts.index], tick_labels=counts.index.astype(str), showfliers=False)
    c.set(title="Alcohol Content by Quality Grade", xlabel="Quality Grade", ylabel="Alcohol (%)")
    
    fig.tight_layout()
    fig.savefig(path,dpi=200)


def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=root/'data')
    ap.add_argument('--out', type=Path, default=root/'figures')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    X,y = load(args.data/'train.csv')
    X_test,_ = load(args.data/'test.csv')
    check_clean(X,X_test,y,args.seed)
    df = check_features(X,y,args.seed)
    plot(X,y,df,args.out/'analysis.png')

if __name__ == '__main__':
    main()