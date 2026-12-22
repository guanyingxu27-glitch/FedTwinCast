#!/usr/bin/env python3
"""Run after orientation_check.py dev and paired. Stop failed screens."""
from pathlib import Path
import csv, argparse, hashlib, json, math
from statistics import mean
import itertools

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('--scripts', type=Path)
    parser.add_argument('--tables', type=Path, required=True)
    args = parser.parse_args()
    assert __debug__
    s = args.scripts or args.base / 'scripts'
    p = s / 'pick_orientation.json'
    out = s / 'guard_choice.json'
    if not p.is_file():
        assert not out.exists()
        print('No advance from development')
        return
    pick = json.loads(p.read_bytes())
    assert pick['advance'] and pick['rows'] == 144
    assert pick['protocol'] == sha(s / 'ORIENT.txt')
    assert pick['codes'] == sha(s / 'orientation.py')
    names = ('dev_grid', 'paired_grid', 'dev_seeds', 'paired_seeds')
    inputs = {name: args.tables / ('orientation_' + name + '.csv') for name in names}
    def rows(k):
        with inputs[k].open(encoding='utf-8-sig', newline='') as inp:
            return list(csv.DictReader(inp))
    first = sorted(rows('dev_grid'), key=lambda r: (-float(r['criterion']), float(r['loss_gap']), r['spec']))
    relevant = rows('paired_grid')
    assert len(first) == 12 and len(rows('dev_seeds')) == 144
    assert len(relevant) == 1 and first[0]['spec'] == pick['selected'] == relevant[0]['spec']
    assert float(first[0]['mean']) > 0
    samples = rows('paired_seeds')
    assert len(samples) == 24 and {r['spec'] for r in samples} == {pick['selected']}
    cells = list(itertools.product(('q15','q30'), ('banking','clinc','massive')))
    gains, losses = [], []
    for x, t in cells:
        subset = [r for r in samples if (r['model'],r['task']) == (x,t)]
        assert sorted(int(r['seed']) for r in subset) == list(range(62003,62007))
        gains.append(mean(float(r['margin']) for r in subset))
        losses.append(mean(float(r['loss_gap']) for r in subset))
    grid = relevant[0]
    for name, value in [('mean',mean(gains)), ('minimum',min(gains)), ('loss_gap',mean(losses)), ('nonnegative',sum(y >= 0 for y in gains))]:
        assert math.isclose(float(grid[name]), value, rel_tol=0., abs_tol=1e-10)
    good = (float(grid['mean']) >= .05 and int(grid['nonnegative']) >= 4 and
            float(grid['minimum']) >= -.25 and float(grid['loss_gap']) <= .005)
    if not good:
        assert not out.exists()
        print('No advance from paired validation')
        return
    record = dict(advance=True, selected=pick['selected'], protocol=sha(s / 'GUARDED.txt'),
                  orientation=pick['codes'], plan=pick['protocol'], source=sha(p),
                  fit=sha(s / 'guard_train.py'), checks={k:sha(f) for k,f in inputs.items()})
    if not out.exists():
        with out.open('xb') as f:
            f.write((json.dumps(record, sort_keys=True)+'\n').encode())
    assert json.loads(out.read_bytes()) == record
    print('Advance', record['selected'], sha(out))

if __name__=='__main__':
    main()
