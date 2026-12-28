# Байесовская сеть · Solar Flare

[Ноутбук](lab4.ipynb) исследует вероятность хотя бы одной вспышки класса C в следующие 24 часа. Набор **Solar Flare (common flares)** закреплён за студентом по его сообщению.

Использован файл flare.data2 из [архива UCI](https://archive.ics.uci.edu/static/public/89/solar+flare.zip). В этой части 1 066 строк и 13 исходных столбцов. В граф вошли 8 предикторов и одна бинарная целевая переменная. Будущие значения двух других типов вспышек не используются. В [graph.json](graph.json) записаны гипотезы о 10 рёбрах до анализа зависимостей.

[Карточка данных UCI](https://doi.org/10.24432/C5530G) · [Условие](https://github.com/MikameO/mai-ml-labs-2026/blob/68a3761fcb3fda71b3c2210e800d2ed4a63b14cd/lab4/README.md) · [Зависимости](requirements.txt)
