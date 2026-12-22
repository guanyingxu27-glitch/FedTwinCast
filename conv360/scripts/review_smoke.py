"""Verify Linux staged constants and the exact audit fixture. This stage does not train a model."""
import sys,os,json,importlib,hashlib
from pathlib import Path
import numpy as np
assert __debug__
S=Path(__file__).parent.resolve()
R=S.parents[1]
assert Path.cwd()==R
mask=R/'data/panels.npz'
if mask.exists():
 assert hashlib.sha256(mask.read_bytes()).hexdigest()=='b890b4a6ece855684fe8d45abefa9d102fb4316e827630a8fd8c7bfa97bdc2ea'
 with np.load(mask,allow_pickle=False)as a:
  assert len(np.unique(a['ids']))==360
  assert hashlib.sha256(a['mask'].tobytes()).hexdigest()=='0efb1f59bc72f9f8236ba7014abcdd16c894de2961e4a497dfa2a9f1bc889b6d'
import review_wide as w,review_sweep as fresh
import review_noack as pa,review_subnormal as adj
import review_sync as ack
assert w.choices.is_file()and ack.OUT==R/'cache/ftc-review-r1/bench'
assert all(fresh.rate(k,0)>0 for k in w.orders)
assert all(w.selected(k)==pa.selected(k)==adj.selected(k)for k in w.orders)
assert len(list(adj.jobs('serial',62001,'multi')))==10
assert w.eq['multipliers']==[1,.5,2,.25,4,.125,8]
assert [w.bins(k)for k in w.eq['ticks']]==[True]*5
assert all(int(round(fresh.rate(k,j)*1000000))>0 for k in w.orders for j in range(7))
for n in ['review_bound','review_extract','review_fast','review_kernel','review_scale','review_shared',
          'review_margin','review_exact','review_cross','review_cycles','review_overlap','review_isolated',
          'review_loop_pair','review_taskdata','review_5g_projection','review_receiver','fixed_projection']:
 mod=importlib.import_module(n)
 assert Path(mod.__file__).resolve().is_relative_to(R)
print('CHECK_OK',w.SZ,w.TASK,w.sha(w.choices),w.sha(w.eplan))
