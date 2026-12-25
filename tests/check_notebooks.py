"""Validate notebook structure, Python syntax, and safe static outputs."""
import ast
import json
import pathlib
import base64
ROOT = pathlib.Path(__file__).resolve().parents[1]
paths = sorted(ROOT.glob('0*/*.ipynb'))
assert len(paths) == 5
for p in paths:
    nb = json.loads(p.read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4
    assert len({c['id'] for c in nb['cells']}) == len(nb['cells'])
    n = 0
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        ast.parse(''.join(cell['source']))
        n += 1
        for o in cell['outputs']:
            assert o['output_type'] in ('stream', 'display_data')
            assert set(o.get('data', {})) <= {'text/plain', 'image/png'}
            if 'image/png' in o.get('data', {}):
                assert base64.b64decode(''.join(o['data']['image/png'])).startswith(b'\x89PNG\r\n\x1a\n')
    print(f'{p.parent.name}: {n} Python code cells parsed.')
print('Five notebooks passed structural, syntax and static output checks.')
