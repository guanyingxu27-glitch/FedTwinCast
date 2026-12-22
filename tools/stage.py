#!/usr/bin/env python3
"""Materialize a self-contained work tree. No cloud API, secret or user profile needed."""
from pathlib import Path
import sys, os, argparse, hashlib, re, json, shutil, urllib.request, tempfile
HOME=Path(__file__).resolve().parents[1]
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  if path.read_bytes()!=data:raise RuntimeError(f"Different file exists at {path}. Use a fresh work directory.")
 else:
  with path.open('xb') as f:f.write(data)
def get(dst,row):
 if not dst.is_file():
  dst.parent.mkdir(parents=True,exist_ok=True)
  if not re.fullmatch(r'https://(huggingface\.co|raw\.githubusercontent\.com|amazon-massive-nlu-dataset\.s3\.amazonaws\.com)/[a-zA-Z0-9_./-]+',row['url']):raise ValueError("unsupported public host")
  print('Retrieving',dst.name,flush=True)
  with tempfile.NamedTemporaryFile(mode='wb',dir=dst.parent,delete=False) as out:
   tmp=Path(out.name)
   try:
    with urllib.request.urlopen(row['url'],timeout=150) as f:
     if not f.geturl().startswith('https://'):raise ValueError('HTTPS required')
     shutil.copyfileobj(f,out,1<<20)
    out.flush()
    if digest(tmp)!=row['sha256']:raise RuntimeError('Content differs from the pinned input. Supply the file with the listed checksum.')
   except BaseException:
    tmp.unlink(missing_ok=True)
    raise
  tmp.replace(dst)
 if digest(dst)!=row['sha256']:raise ValueError(f"Input digest mismatch at {dst}")
def prepare(out):
 if out==HOME or out.is_relative_to(HOME) or not re.fullmatch('/[a-zA-Z0-9_./-]+',str(out)) or out.parent==out:
  raise ValueError('Use a new absolute work directory outside the checkout, with no spaces.')
 out.mkdir(parents=True,exist_ok=True)
 mark=out/'.fedtwincast'
 if any(out.iterdir()) and not mark.is_file():raise ValueError('Select an empty directory')
 put(mark,b'FedTwinCast workspace 1\n')
 for name in ('src','conv360/scripts','repl24/large_code','repl24/serializer2','repl24/flex3','repl24/scripts'):
  for path in sorted((HOME/name).iterdir()):
   if path.name.startswith('review_'):continue
   if not path.is_file() or path.suffix not in {'.py','.sh','.json','.cpp','.txt'}:continue
   data=path.read_bytes()
   if path.suffix!='.json':
    # Map each original prefix exactly once. A user may choose a run
    # directory below either historical absolute prefix.
    target={b'/dev/shm/':str(out/'cache').encode()+b'/',b'/root/tmc190':str(out).encode()}
    data=re.sub(br'/dev/shm/|/root/tmc190',lambda m:target[m.group()],data)
    if path.suffix=='.py':compile(data,str(path),'exec')
   put(out/name/path.name,data)
 for name in ('data','model','repl24/large','conv360/aux','conv360/logs','conv360/analysis','cache'):
  (out/name).mkdir(parents=True,exist_ok=True)
 for tag in ('massive','clinc','banking'):
  for p in ('tasks','repl24/large','cache/r190-tmc-3b'):
   (out/p/tag).mkdir(parents=True,exist_ok=True)
 data=(HOME/'conv360/masks360.npz').read_bytes()
 if hashlib.sha256(data).hexdigest()!='899234e5537f16aff6fd04b9ce2ef74d2a8fd32eb28af55c03182dec45d5b33b':raise ValueError('Unexpected packet window identity')
 put(out/'conv360/analysis/masks360.npz',data)
 import review_install
 review_install.install(out)
 print('Installed code in',out)
def assets(out,size,task):
 assert (out/'.fedtwincast').is_file()
 refs=json.loads((HOME/'sources.json').read_text())
 manifest={};big={}
 for rel,row in refs.items():
  if rel.startswith('data/') and not rel.startswith('data/'+task):continue
  if rel.startswith('cache/') and size!='q30':continue
  if rel=='model/model.safetensors' and size!='q15':continue
  dst=(out/rel).resolve()
  assert dst.is_relative_to(out)
  get(dst,row)
  if rel.startswith('cache/'):big[dst.name]=dict(bytes=dst.stat().st_size,sha=row['sha256'])
  else:manifest[rel]=row['sha256']
 if task=='massive':put(out/'data/massive11.json',json.dumps({'sha':manifest['data/massive11.tar.gz']}).encode())
 if size=='q30':put(out/'repl24/large/model.json',(json.dumps(big,sort_keys=True,indent=1)+'\n').encode())
 # The data builder requires all files listed here to pass independent checks.
 # Only selected task assets are needed for its current invocation.
 f=out/'data/manifest.json'
 if f.exists():
  current=json.loads(f.read_text());assert all(manifest[k]==current[k] for k in manifest.keys()&current.keys())
  manifest={**current,**manifest}
 f.write_text(json.dumps(manifest,sort_keys=True)+'\n')
 print('Checked assets for',size,task)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('output',type=Path)
 p.add_argument('--assets',action='store_true')
 p.add_argument('--size',choices=['q15','q30'],default='q15')
 p.add_argument('--task',choices=['massive','clinc','banking'],default='massive')
 a=p.parse_args()
 if os.name!='posix' or not __debug__:raise SystemExit('Run on Linux with assertions enabled')
 work=a.output.resolve()
 prepare(work)
 if a.assets:assets(work,a.size,a.task)
