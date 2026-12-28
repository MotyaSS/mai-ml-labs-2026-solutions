"""Кластеризация и t-SNE для малых выборок, без приближённого поиска соседей."""
import numpy as np
from models import sqdist


def kmeans(X, k, n_init=30, random_state=42):
    """Инициализация k-means++, затем шаги Ллойда до стабилизации назначений."""
    rng = np.random.RandomState(random_state)
    best = np.inf
    for _ in range(n_init):
        centers = [X[rng.randint(len(X))]]
        for _ in range(k-1):
            dist = sqdist(X, np.array(centers)).min(1)
            centers.append(X[rng.choice(len(X), p=dist/dist.sum())])
        centers = np.array(centers)
        prev = None
        for _ in range(300):
            dist = sqdist(X, centers)
            z = dist.argmin(1)
            if np.array_equal(z, prev):
                break
            prev = z
            for c in range(k):
                members = X[z == c]
                centers[c] = members.mean(0) if len(members) else X[dist.min(1).argmax()]
        inertia = ((X - centers[z])**2).sum()
        if inertia < best:
            best = inertia
            # Упорядочим номера по убыванию размера кластера.
            order = np.argsort(-np.bincount(z, minlength=k), kind='stable')
            labels = np.argsort(order)[z]
    return best, labels


def silhouette(X, z):
    D = np.sqrt(sqdist(X, X))
    np.fill_diagonal(D, 0)
    means = np.column_stack([D[:, z == c].mean(1) for c in range(z.max()+1)])
    n = np.bincount(z)[z]
    row = np.arange(len(X))
    own = means[row, z] * n / np.maximum(n-1, 1)
    means[row, z] = np.inf
    other = means.min(1)
    values = (other-own) / np.maximum(np.maximum(own, other), 1e-15)
    return np.where(n == 1, 0, values).mean()


def ari(a, b):
    # Пары объектов, совпавшие в обоих разбиениях, с поправкой на случайность.
    def pairs(n):
        return np.sum(n * (n - 1) / 2)
    counts = np.zeros((a.max()+1, b.max()+1), dtype=int)
    np.add.at(counts, (a, b), 1)
    s1, s2 = pairs(counts.sum(0)), pairs(counts.sum(1))
    expected = s1 * s2 / pairs(len(a))
    denom = (s1+s2) / 2 - expected
    return (pairs(counts) - expected) / denom if denom else 1.0


def tsne(X, perplexity, random_state=42, steps=800):
    """Точная t-SNE. Полные попарные матрицы допустимы при n = 440."""
    n = len(X)
    D = sqdist(X, X)
    np.fill_diagonal(D, np.inf)
    D -= D.min(1)[:, None]
    # Двоичный поиск точности гауссовского ядра под заданную энтропию.
    low, high = np.full(n, -24.), np.full(n, 24.)
    for _ in range(48):
        mid = (low+high)/2
        prob = np.exp(-np.exp(mid[:, None]) * D)
        prob /= prob.sum(1, keepdims=True)
        entropy = -(prob * np.log(np.maximum(prob, 1e-300))).sum(1)
        diffuse = entropy > np.log(perplexity)
        low, high = np.where(diffuse, mid, low), np.where(diffuse, high, mid)
    P = (prob + prob.T) / (2*n)
    Y = np.random.RandomState(random_state).normal(0, 1e-4, (n, 2))
    velocity, gains = np.zeros_like(Y), np.ones_like(Y)
    # Градиент KL(P||Q) с ранним усилением притяжения и инерцией.
    for i in range(steps):
        kernel = 1 / (1 + sqdist(Y, Y))
        np.fill_diagonal(kernel, 0)
        Q = kernel / kernel.sum()
        W = ((12 if i < 200 else 1) * P - Q) * kernel
        gradient = 4 * (W.sum(1)[:, None] * Y - W @ Y)
        gains = np.where(gradient*velocity < 0, gains+0.2, np.maximum(gains*0.8, 0.01))
        velocity = (0.5 if i < 200 else 0.8) * velocity - 75 * gains * gradient
        Y += velocity
        Y -= Y.mean(0)
    assert np.isfinite(Y).all()
    return Y


def local_overlap(X, Y, k=10):
    def nearest(A):
        D = sqdist(A, A)
        np.fill_diagonal(D, np.inf)
        return np.argsort(D, axis=1)[:, :k]
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(nearest(X), nearest(Y))])
