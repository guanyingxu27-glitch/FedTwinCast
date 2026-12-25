if not __debug__:raise SystemExit('Run with assertions enabled')
from pathlib import Path
import csv,sys,hashlib,itertools,json
import numpy as np
home=Path(__file__).resolve().parents[1]
T=home/'tables'
cfg=json.loads((home/'code/protocol.json').read_bytes())
sums=lambda x:hashlib.sha256(x).hexdigest()
def sig(x):return sums(np.ascontiguousarray(x).tobytes())
def read(x):return json.loads(x.read_bytes())
rows=[]
known={k:sums((home/'sealed'/f'{k}_actions.npz').read_bytes()) for k in cfg['models']}
for size,task,sd,idx in itertools.product(cfg['models'],cfg['tasks'],cfg['seeds'],range(15)):
    path=home/'evidence/results'/size/task/f's{sd}_p{idx:02d}.npz'
    if not path.exists()and '--interim'in sys.argv:continue
    meta=read(path.with_suffix('.json'))
    assert (meta['size'],meta['task'],meta['seed'],meta['panel'])==(size,task,sd,idx)
    assert meta['mode']=='archive_checked' and meta['sealed']==known[size] and meta['sha']==sums(path.read_bytes())
    assert meta['plan']==sums((home/'code/protocol.json').read_bytes()) and meta['code']==sums((home/'code/paired.py').read_bytes())
    row=dict(selection_mode=meta.get('selection_mode','archived'),model=size,task=task,seed=sd,panel=idx,source=meta['source'],plan=meta['plan'],decisions=meta['sealed'],local_wire=meta['wirelp'],reverse_calls=len(meta['retries']),reverse_rounds=' '.join(map(str,meta['retries'])))
    with np.load(path)as v:
        pred=v['pred'];y=v['y'];who=v['who']
        assert v['loss'].shape==(360,4,24)
        assert pred.shape==(360,4,len(y)) and np.unique(who).size==24
        right=pred==y
        edge=[j+1 for j in range(360)if not (right[j,1]==right[j,2]).all()]
        truth=right.sum(2)

        assert (truth[0:13,0]==truth[0:13,2]).all()
        x=dict(predict=sig(pred),ce=sig(v['ce']),metric=sig(v['loss']),same=sig(v['eq']),
          n=len(y),replays=360*len(y),original_hits=int(truth[:,0].sum()),single_hits=int(truth[:,1].sum()),ftc_hits=int(truth[:,2].sum()),local_hits=int(truth[:,3].sum()),rounds_changed_vs_single=len(edge))
        row.update(x)
    rows.append(row)
if '--interim'in sys.argv:
    print('Matched input-output receipts',len(rows));raise SystemExit
assert len(rows)==len(cfg['models'])*len(cfg['tasks'])*len(cfg['seeds'])*cfg['links']
assert len({x['selection_mode'] for x in rows})==1
with (T/'long_total.csv').open(encoding='utf8') as f:
    full=[x for x in csv.DictReader(f) if x['window']=='full']
assert len(full)==len(cfg['methods']) and {int(x['requests']) for x in full}=={sum(x['replays'] for x in rows)}
with (T/'replay_receipts.csv').open('w',encoding='utf8',newline='')as f:
    out=csv.DictWriter(f,list(rows[0]));out.writeheader();out.writerows(rows)
with (T/'long_total.csv').open(encoding='utf8')as f:
    totals={r['method']:int(r['hits'])for r in csv.DictReader(f)if r['window']=='full'}
for name,k in zip(cfg['methods'],['original','single','ftc','local']):
    assert sum(x[k+'_hits']for x in rows)==totals[name]
print('Network traces and direct totals verified:',len(rows))
