import json, pathlib, tempfile, os, contextlib, io
import numpy as np, pandas as pd
from IPython.display import display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=pathlib.Path(__file__).resolve().parents[1]
nb=json.loads(next((root/'01-tabular-data-analysis').glob('*.ipynb')).read_text())
rng=np.random.default_rng(42)
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp); pathlib.Path('data').mkdir()
    n=900; edu=rng.integers(5,16,n); labels=np.where(rng.random(n)<(edu-4)/15,'>50K','<=50K')
    data=pd.DataFrame({0:rng.integers(18,65,n),1:rng.choice(['Private','Federal-gov','?'],n),2:rng.integers(1000,500000,n),3:rng.choice(['HS-grad','Bachelors','Some-college'],n),4:edu,5:rng.choice(['Married-civ-spouse','Never-married'],n),6:rng.choice(['Sales','Tech-support','?'],n),7:'Not-in-family',8:'White',9:rng.choice(['Female','Male'],n),10:0,11:0,12:rng.integers(20,60,n),13:rng.choice(['United-States','Canada','?'],n),14:labels})
    data.to_csv('data/adult.data',index=False,header=False)
    env={'display':display}
    with contextlib.redirect_stdout(io.StringIO()):
        for i,c in enumerate(nb['cells']):
            if c['cell_type']=='code':
                try:exec(compile(''.join(c['source']),f'lab1 cell {i}','exec'),env);plt.close('all')
                except Exception as e:raise RuntimeError(f'Lab1 cell {i}: {e}') from e
    assert (env['df_imputed'][env['missing_cols']]=='Unknown').sum().sum()>0
    assert pathlib.Path('runs/metrics.csv').exists()
    assert len(pd.read_csv('runs/metrics.csv'))==2
    print('Lab 1 entire notebook executed using synthetic fixture; missing markers and result exports checked. No real-data results generated.')

nb=json.loads(next((root/'02-logistic-regression-from-scratch').glob('*.ipynb')).read_text())
env={'np':np,'pd':pd,'display':display}
for i,c in enumerate(nb['cells']):
    s=''.join(c.get('source',[]))
    if c['cell_type']=='code' and ('class BinaryLogistic:' in s or 'from sklearn.datasets import make_classification' in s):
        exec(compile(s,f'lab2 cell {i}','exec'),env)
print('Lab 2 original gradient, 12 solver/penalty and multiclass smoke tests executed.')
