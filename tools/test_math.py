"""Короткие проверки вычислений без Jupyter и scikit-learn."""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_io import read_uci, split_ids
from models import Trees, linear
from evaluation import binary_metrics, folds, thresholds, shapley, regression
from clustering import ari, silhouette, kmeans


def check():
    wine = read_uci('wine')
    assert len(wine) == 6497 and wine.duplicated().sum() == 1177
    assert read_uci('wholesale').shape == (440, 8)
    df = wine.drop_duplicates()
    y = df.quality.to_numpy()
    X = df.drop(columns='quality').to_numpy()
    tr, te = split_ids(len(y))
    assert len(set(tr) | set(te)) == len(y) and not set(tr) & set(te)
    assert len(te) == 1064
    assert round(regression(y[te],linear(X[tr], y[tr], X[te]))['R²'],3) == .309
    b = (y>=7).astype(int)
    tr, te = split_ids(len(y),b)
    assert b[te].sum() == 202
    assert round(binary_metrics(b[te],linear(X[tr],b[tr],X[te],True))['F1'],3) == .369
    for t,v in folds(b[tr],True):
        assert len(t)+len(v)==len(tr) and not set(t)&set(v)
    # Прямой подсчёт ошибок для всех порогов, включая совпавшие оценки.
    y = np.array([0,1,0,1,1,0,0])
    p = np.array([0,.6,.6,.3,1,1,.5])
    for t,f1,fp,fn,cost in thresholds(y,p).to_numpy():
        pred = p>=t
        a,b0 = np.sum(pred & (y==0)), np.sum(~pred & (y==1))
        assert (a,b0,1000*a+300*b0) == (fp,fn,cost)
        assert np.isclose(f1,2*np.sum(pred*y)/(pred.sum()+y.sum()))
    assert binary_metrics(y,y)['AP']==1 and binary_metrics(y,y)['PR-AUC']==1
    data = np.array([[0.],[1.],[9.],[10.]])
    _, z = kmeans(data, 2)
    truth = np.array([0,0,1,1])
    assert ari(z, truth)==1 and ari(1-z, truth)==1
    assert np.isclose(ari(truth,np.array([1,0,1,0])), -.5)
    assert np.isclose(silhouette(data,z), ((1-1/9.5)+(1-1/8.5))/2)
    tree = Trees('tree',1,1,1,1).fit(data,truth)
    assert np.array_equal(tree.predict(data),truth)
    assert tree.feature_importances_[0]==1
    base,phi = shapley(tree.predict, data, data, draws=12)
    assert np.allclose(phi.ravel()+base,truth)
    print('OK: данные, разбиения, базовые метрики, пороги, кластеры, дерево, вклады Шепли')


if __name__ == '__main__':
    check()
