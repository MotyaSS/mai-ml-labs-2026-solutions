"""Небольшие модели на NumPy. Вход X числовой, без пропусков."""
import numpy as np


def _cuts(x):
    # Границы определяются только по обучающей части данного фолда.
    levels = np.unique(x)
    if levels.size <= 128:
        return (levels[1:] + levels[:-1]) / 2
    return np.unique(np.quantile(x, np.arange(1, 128) / 128))


def _encode(X, cuts):
    return np.column_stack([np.searchsorted(c, x) for c, x in zip(cuts, X.T)])


def _tree(X, y, ids, rng, depth, leaf, m):
    """CART с гистограммами. Для бинарного y дисперсия равна половине Gini."""
    p = X.shape[1]
    gains = np.zeros(p)
    nodes = []

    def grow(idx, d):
        pos = len(nodes)
        v = y[idx]
        n = len(v)
        # У листа обе ссылки ведут на него самого.
        nodes.append([0, 0, pos, pos, v.mean()])
        if d == 0 or n < 2 * leaf or v.min() == v.max():
            return pos

        cols = rng.choice(p, m, replace=False) if m < p else np.arange(p)
        codes = X[np.ix_(idx, cols)] + 128 * np.arange(m)
        # Для каждого признака одним проходом считаем размеры и суммы слева.
        def prefix(weights=None):
            bins = np.bincount(codes.ravel(), weights=weights, minlength=m * 128)
            return bins.reshape(m, 128).cumsum(axis=1)

        left = prefix()
        sums = prefix(np.repeat(v, m))
        valid = (left >= leaf) & (n - left >= leaf)
        gain = (sums - left * v.mean()) ** 2 * n / np.maximum(left * (n - left), 1)
        gain[~valid] = -1
        i, cut = np.unravel_index(gain.argmax(), gain.shape)
        if gain[i, cut] > 1e-12:
            col = cols[i]
            gains[col] += gain[i, cut]
            mask = X[idx, col] <= cut
            a = grow(idx[mask], d - 1)
            b = grow(idx[~mask], d - 1)
            nodes[pos][:4] = [col, cut, a, b]
        return pos

    grow(ids, depth)
    return np.asarray(nodes), gains


def _predict_tree(tree, X):
    f, cut, a, b = tree[:, :4].astype(int).T
    row = np.arange(len(X))
    node = np.zeros(len(X), dtype=int)
    while True:
        new = np.where(X[row, f[node]] <= cut[node], a[node], b[node])
        if np.array_equal(new, node):
            return tree[node, 4]
        node = new


class Trees:
    """Дерево, bootstrap-лес или градиентный бустинг по квадратичной потере."""
    def __init__(self, kind='forest', n=96, depth=16, leaf=3, m=5, rate=0.08, random_state=42):
        self.kind, self.n, self.depth = kind, n, depth
        self.leaf, self.m, self.rate, self.random_state = leaf, m, rate, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.cuts_ = [_cuts(x) for x in X.T]
        Z = _encode(X, self.cuts_)
        rng = np.random.RandomState(self.random_state)
        self.trees_ = []
        gain = np.zeros(X.shape[1])
        self.base_ = y.mean() if self.kind == 'boost' else 0.0
        self.weight_ = self.rate if self.kind == 'boost' else 1.0 / self.n
        fitted = np.full(len(y), self.base_)
        for _ in range(self.n):
            ids = rng.randint(len(y), size=len(y)) if self.kind == 'forest' else np.arange(len(y))
            target = y - fitted if self.kind == 'boost' else y
            tree, g = _tree(Z, target, ids, rng, self.depth, self.leaf, self.m)
            gain += g
            self.trees_.append(tree)
            if self.kind == 'boost':
                fitted += self.rate * _predict_tree(tree, Z)
        self.feature_importances_ = gain / max(gain.sum(), 1e-15)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        Z = _encode(np.asarray(X, float), self.cuts_)
        return self.base_ + self.weight_ * sum(_predict_tree(t, Z) for t in self.trees_)

    def predict_proba(self, X):
        p = np.clip(self.predict(X), 0, 1)
        return np.column_stack([1 - p, p])


def standardize(X, V):
    mean, std = X.mean(axis=0), X.std(axis=0)
    scale = np.where(std > 0, std, 1)
    return (X - mean) / scale, (V - mean) / scale


def linear(X, y, V, logistic=False):
    """МНК или логистическая регрессия с L2 (C=1), без штрафа за свободный член."""
    A, B = standardize(X, V)
    A = np.column_stack([np.ones(len(A)), A])
    B = np.column_stack([np.ones(len(B)), B])
    if not logistic:
        return B @ np.linalg.lstsq(A, y, rcond=None)[0]

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

    w = np.zeros(A.shape[1])
    penalty = np.eye(len(w))
    penalty[0, 0] = 0
    for _ in range(50):
        p = sigmoid(A @ w)
        gradient = A.T @ (p - y) + penalty @ w
        hessian = (A.T * (p * (1 - p))) @ A + penalty
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return sigmoid(B @ w)


def sqdist(A, B):
    return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * (A @ B.T), 0)


def neighbors(X, y, V, k=13):
    idx = np.argpartition(sqdist(V, X), k - 1, axis=1)[:, :k]
    return y[idx].mean(axis=1)


def svm(X, y, V, random_state=42):
    """RBF SVM. Двойственная задача с L2-регуляризацией смещения, C=1."""
    gamma = 1 / (X.shape[1] * X.var())
    K = np.exp(-gamma * sqdist(X, X)) + 1
    labels = 2.0 * y - 1
    alpha = np.zeros(len(y))
    margin = np.zeros(len(y))
    rng = np.random.RandomState(random_state)
    # Координатный спуск по двойственным переменным с проекцией на [0, C].
    for _ in range(150):
        max_change = 0
        for i in rng.permutation(len(y)):
            delta = (1 - labels[i] * margin[i]) / K[i, i]
            delta = max(-alpha[i], min(1 - alpha[i], delta))
            if abs(delta) > 1e-9:
                alpha[i] += delta
                margin += (delta * labels[i]) * K[i]
                max_change = max(max_change, abs(delta))
        if max_change < 1e-4:
            break
    return (np.exp(-gamma * sqdist(V, X)) + 1) @ (labels * alpha)
