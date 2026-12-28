"""Два независимых запуска в Jupyter. Копии пишутся в каталог проверки."""
from pathlib import Path
import json
import os
import sys
import tempfile
import hashlib

ROOT = Path(__file__).resolve().parents[1]
CHECKS = {
    1: """from sklearn.metrics import r2_score, mean_absolute_error
assert np.isclose(r2_score(truth, pred), test_best['R²'])
assert np.isclose(mean_absolute_error(truth, pred), test_best['MAE'])
assert abs(test_best['R²']-0.40996) < 0.000005 and abs(test_best['MAE']-0.51253) < 0.000005
assert abs(raw_score['R²']-0.48740) < 0.000005 and overlap == 359
assert best == ('forest',128,18,2,4)
""",
    2: """from sklearn.metrics import f1_score, average_precision_score, precision_recall_curve, auc
sk_p,sk_r,_ = precision_recall_curve(truth,score)
assert abs(f1_score(truth,score>=t_f1)-0.57859) < 0.000005
assert abs(auc(sk_r,sk_p)-0.59047) < 0.000005
assert np.isclose(average_precision_score(truth,score),results.loc['Максимум F1','AP'])
assert results.loc['Минимум потерь','потери, ₽'] == 59100
assert np.allclose([t_f1,t_cost],[0.33128,0.85590],rtol=0,atol=0.000005)
""",
    3: """from sklearn.metrics import adjusted_rand_score, silhouette_score
assert np.isclose(adjusted_rand_score(channel,final),ari(final,channel))
assert np.isclose(silhouette_score(Zlog,final),silhouette(Zlog,final))
assert abs(ari(final,channel)-0.51354)<0.000005
assert sorted(np.bincount(final)) == [188,252]
""",
    4: """assert len(test)==214 and len(train)==852
assert len(cpt)==54 and (cpt.n==0).sum()==21
assert np.isclose(metrics(p_manual)['BA по доле'],0.6639181554435791)
assert np.isclose(log_loss(y_true,p_manual),0.4385442307939209)
assert np.isclose(log_loss(y_true,p_nb),0.7112514618892367)
assert np.allclose(queries['P(C=1)'],[.06775446,.26761237,.59015025])
assert metrics(p_manual)['BA при 0,5'] > baseline
assert np.isclose(metrics(p_coarse)['BA по доле'],0.6746068102)
"""
}


def normalized(nb):
    """Текст, таблицы и рисунки без технических идентификаторов и времени."""
    payload = []
    for c in nb.cells:
        if c.cell_type != 'code':
            continue
        outputs = []
        for o in c.outputs:
            if o.output_type == 'stream':
                if o.name == 'stderr':
                    print(o.text, file=sys.stderr)
                if outputs and outputs[-1].get('stream') == o.name:
                    outputs[-1]['text'] += o.text
                else:
                    outputs.append({'stream': o.name, 'text': o.text})
            else:
                outputs.append(dict(o.data))
        payload.append(outputs)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf8')


def execute(n, folder, nbformat, NotebookClient):
    path = ROOT / f'lab{n}' / f'lab{n}.ipynb'
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs, cell.execution_count = [], None
            cell.metadata.pop('execution', None)
    # Контроль величин после последней ячейки. Эта проверка не попадает в копию.
    nb.cells.append(nbformat.v4.new_code_cell(CHECKS[n]))
    client = NotebookClient(nb, timeout=900, kernel_name='mai-check', allow_errors=False,
                            record_timing=False, resources={'metadata': {'path': str(path.parent)}})
    client.execute()
    nb.cells.pop()
    cells = [c for c in nb.cells if c.cell_type == 'code']
    assert [c.execution_count for c in cells] == list(range(1,len(cells)+1))
    assert all(any('image/png' in o.get('data', {}) for o in c.outputs)
               for c in cells if 'plot' in c.metadata.get('tags', []))
    assert not any(o.output_type == 'error' for c in cells for o in c.outputs)
    nbformat.validate(nb)
    nbformat.write(nb, folder / path.name)
    return hashlib.sha256(normalized(nb)).hexdigest()


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('labs', nargs='*', type=int, help='Номера работ (по умолчанию все)')
    parser.add_argument('--out', type=Path, default=ROOT/'.check')
    args = parser.parse_args()
    dst = args.out.resolve()
    dst.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dst) as td:
        kernels = Path(td) / 'kernels' / 'mai-check'
        kernels.mkdir(parents=True)
        spec = dict(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                    display_name='MAI check', language='python')
        (kernels / 'kernel.json').write_text(json.dumps(spec), encoding='utf8')
        os.environ.update(JUPYTER_PATH=td, IPYTHONDIR=str(Path(td)/'ipython'), PYTHONHASHSEED='42',
                          JUPYTER_RUNTIME_DIR=str(Path(td)/'runtime'), JUPYTER_CONFIG_DIR=str(Path(td)/'config'),
                          MPLBACKEND='module://matplotlib_inline.backend_inline',
                          VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        os.environ.setdefault('MPLCONFIGDIR',str(Path(td)/'mpl'))
        import nbformat
        from nbclient import NotebookClient
        for n in args.labs or CHECKS:
            digests = []
            for run in ['A','B']:
                print(f'lab{n} · чистое ядро {run}',flush=True)
                directory = dst / run
                directory.mkdir(exist_ok=True)
                digests.append(execute(n,directory,nbformat,NotebookClient))
                print(digests[-1],flush=True)
            if digests[0] != digests[1]:
                raise RuntimeError(f'lab{n}: различаются результаты двух запусков')
            saved = nbformat.read(ROOT/f'lab{n}'/f'lab{n}.ipynb', as_version=4)
            if any(c.get('outputs') for c in saved.cells):
                if hashlib.sha256(normalized(saved)).hexdigest() != digests[0]:
                    raise RuntimeError(f'lab{n}: новые выводы отличаются от сохранённых, проверьте версии среды')
            print(f'lab{n}: два запуска без ошибок, совпали тексты, таблицы и графики',flush=True)


if __name__ == '__main__':
    main()
