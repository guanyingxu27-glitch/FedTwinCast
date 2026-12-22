"""Build a Linux worktree for all additional probes from the fixed sources."""
from pathlib import Path
from stage import HOME,put,digest
import re,json
# The original sources stay byte-identical in the archive. Adapt runtime references only.
def install(out):
 root=HOME/'conv360/scripts';dst=out/'conv360/scripts'
 for p in root.glob('review_*'):
  if p.suffix not in ('.py','.json','.cc','.sh'):continue
  data=p.read_bytes()
  if p.suffix in ('.py','.sh'):
   # All protocols now share one host. No SSH, private paths, or copy between hosts.
   data=data.replace(b'/dev/shm/ftc-verify-input',b'/dev/shm/ftc-review-r1/bench')
   table={b'/dev/shm/':str(out/'cache').encode()+b'/',b'/root/tmc190':str(out).encode()}
   data=re.sub(br'/dev/shm/|/root/tmc190',lambda m:table[m.group()],data)
   data=data.replace(b"choices=DIR/'shared_range'",b"choices=DIR/'review_selections'")
   if p.suffix=='.py':compile(data,str(p),'exec')
  elif p.name in ('review_wide_plan.json','review_noack_plan.json'):
   # Pass the original digest gate BEFORE binding the remapped code. The sweep grid never changes.
   k='prefix_code_sha256_start' if 'wide' in p.name else 'training_module'
   orig=root/'review_equal.py'
   assert digest(orig).startswith('6a5e63d9eb3d')
   pin=json.loads(data)[k];assert pin==digest(orig)[:12]
   py=orig.read_bytes().replace(b"choices=DIR/'shared_range'",b"choices=DIR/'review_selections'")
   py=py.replace(b'/dev/shm/',str(out/'cache').encode()+b'/')
   import hashlib
   assert py.count(str(out/'cache').encode())==1
   assert data.count(pin.encode())==1
   data=data.replace(pin.encode(),hashlib.sha256(py).hexdigest()[:12].encode())
  put(dst/p.name,data)
 assert digest(dst/'review_equal.py').startswith(json.loads((dst/'review_noack_plan.json').read_text())['training_module'])
 for q in ('q15','q30'):
  for ds in ('massive','banking','clinc'):
   sub=Path(q)/ds/'selection.json'
   put(out/'conv360/analysis/review_selections'/sub,(HOME/'review/choices'/sub).read_bytes())
 origins=json.loads((root/'review_repeat_plan.json').read_bytes())['original_files']
 assert all(digest(root/k)==v for k,v in origins.items())
 put(dst/'review_paths.json',(json.dumps({k:digest(dst/k) for k in origins},sort_keys=True)+'\n').encode('utf8'))
 c=HOME/'conv360'/'links-audit.npz'
 assert digest(c)=='b890b4a6ece855684fe8d45abefa9d102fb4316e827630a8fd8c7bfa97bdc2ea'
 put(out/'data/panels.npz',c.read_bytes())
