"""Локальное чтение данных UCI и независимая проверка индексов разбиения."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
import pandas as pd

HASHES = {
    'wine': '3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4',
    'wholesale': '647e6a61683ed23f48c7b04e1e2be78835eca8758b32267603fc42a1479dbfb8'
}


def read_uci(name):
    path = Path(__file__).resolve().parent / 'data' / f'{name}.zip'
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f'Контрольная сумма не совпала для {path.name}')
    with ZipFile(path) as archive:
        if name == 'wholesale':
            return pd.read_csv(archive.open('Wholesale customers data.csv'))
        data = []
        for color, flag in [('red', 1), ('white', 0)]:
            df = pd.read_csv(archive.open(f'winequality-{color}.csv'), sep=';')
            data.append(df.assign(is_red=flag))
        return pd.concat(data, ignore_index=True)


def split_ids(n, stratify=None, random_state=42):
    """80/20. Сначала тест в случайной перестановке или пропорциональный отбор."""
    rng = np.random.RandomState(random_state)
    n_test = int(np.ceil(0.2 * n))
    if stratify is None:
        order = rng.permutation(n)
        return order[n_test:], order[:n_test]
    groups = [np.flatnonzero(stratify == c) for c in np.unique(stratify)]
    expected = np.array(list(map(len, groups))) * ((n - n_test) / n)
    sizes = np.floor(expected).astype(int)
    # В Wine Quality две страты и нет равенства дробных остатков.
    extra = n - n_test - sizes.sum()
    sizes[np.argsort(-(expected - sizes))[:extra]] += 1
    parts = [rng.permutation(group) for group in groups]
    train = np.concatenate([group[:k] for group, k in zip(parts, sizes)])
    test = np.concatenate([group[k:] for group, k in zip(parts, sizes)])
    return rng.permutation(train), rng.permutation(test)
