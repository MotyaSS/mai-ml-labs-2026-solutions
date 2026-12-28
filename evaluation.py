"""Разбиение train, метрики и диагностика прогнозов."""
import numpy as np
import pandas as pd
from models import Trees


def folds(y, binary=False, k=4, random_state=42):
    rng = np.random.RandomState(random_state)
    groups = [np.flatnonzero(y == c) for c in [0, 1]] if binary else [np.arange(len(y))]
    pieces = [np.array_split(rng.permutation(g), k) for g in groups]
    cv = []
    for i in range(k):
        valid = np.sort(np.concatenate([part[i] for part in pieces]))
        train = np.setdiff1d(np.arange(len(y)), valid)
        cv.append((train, valid))
    assert np.array_equal(np.sort(np.concatenate([v for _, v in cv])), np.arange(len(y)))
    return cv


def oof(X, y, cv, predict):
    p = np.full(len(y), np.nan)
    for t, v in cv:
        p[v] = predict(X[t], y[t], X[v])
    assert np.isfinite(p).all()
    return p


def regression(y, p):
    return {'R²': 1 - np.sum((p-y)**2) / np.sum((y-y.mean())**2),
            'MAE': np.mean(np.abs(p-y))}


def pr_curve(y, p):
    # Пороги берём на границах групп одинаковых оценок, чтобы не разбивать ничьи.
    order = np.argsort(-p, kind='stable')
    stops = np.r_[np.flatnonzero(np.diff(p[order])), len(p)-1]
    tp = np.cumsum(y[order])[stops]
    recall = np.r_[0, tp / y.sum()]
    precision = np.r_[1, tp / (stops+1)]
    return recall, precision


def binary_metrics(y, score, threshold=0.5):
    yes = score >= threshold
    tp = int(y[yes].sum())
    fp, fn = int(yes.sum() - tp), int(y.sum() - tp)
    r, p = pr_curve(y, score)
    return {'F1': 2*tp / (2*tp+fp+fn), 'PR-AUC': np.trapezoid(p, r),
            'AP': np.diff(r) @ p[1:], 'accuracy': np.mean(yes == y),
            'TP': tp, 'FP': fp, 'FN': fn, 'потери, ₽': fp*1000 + fn*300}


def thresholds(y, p):
    levels = np.unique(np.r_[0., p, 0.5, 1., np.nextafter(1., 2.)])
    # Явно учитываем вариант «все обычные», даже если есть прогноз ровно 1.
    order = np.argsort(p)
    n = np.searchsorted(p[order], levels, side='left')
    fn = np.r_[0, y[order].cumsum()][n]
    tp = y.sum() - fn
    fp = len(y) - n - tp
    return pd.DataFrame({'порог': levels, 'F1': 2*tp/(2*tp+fp+fn),
                         'FP': fp, 'FN': fn, 'потери, ₽': fp*1000+fn*300})


def permutation(model, X, y, metric, repeats=10, random_state=42):
    rng = np.random.RandomState(random_state)
    base = metric(y, model(X))
    drops = np.zeros((X.shape[1], repeats))
    for j in range(X.shape[1]):
        Z = X.copy()
        for r in range(repeats):
            Z[:, j] = rng.permutation(X[:, j])
            drops[j, r] = base - metric(y, model(Z))
    return drops.mean(1), drops.std(1)


def leakage(raw, train, test):
    return pd.MultiIndex.from_frame(raw.iloc[test]).isin(pd.MultiIndex.from_frame(raw.iloc[train])).sum()


def shapley(predict, train, samples, draws=128, random_state=42):
    """Оценка Shapley. Фон и порядок добавления признаков выбираются случайно."""
    rng = np.random.RandomState(random_state)
    n, d = samples.shape
    bg = train[rng.randint(len(train), size=draws)]
    current = np.broadcast_to(bg, (n, draws, d)).copy()
    order = np.array([rng.permutation(d) for _ in range(draws)])
    values = np.zeros_like(current)
    before = predict(bg)
    baseline = before.mean()
    for cols in order.T:
        current[:, np.arange(draws), cols] = samples[:, cols]
        after = predict(current.reshape(-1, d)).reshape(n, draws)
        values[:, np.arange(draws), cols] = after - before
        before = after
    phi = values.mean(1)
    assert np.allclose(baseline + phi.sum(1), predict(samples))
    return baseline, phi
