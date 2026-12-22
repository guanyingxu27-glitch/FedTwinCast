"""Take the validation choices from the original cohort, without opening a test record.
Run after the first cap has been sealed (wide) or the lower cap sealed (tight).
"""
from pathlib import Path
import json,argparse
ORDER=('ffa','flex','rot','fedex','fedotab','fedsb')
def derive(base,tag):
 out={}
 for x in ['q15','q30']:
  for t in ['massive','clinc','banking']:
   def load(path):
    d=json.loads((base/path).read_text(encoding='utf-8'))
    assert (d['size'],d.get('task',d.get('tasks')))==(x,t)
    if 'choice' in d:
     v=d['correct'];assert len(v)==7 and d['choice']==v.index(max(v))
    else:
     assert len(d['scores'])==7
     for i,sel in enumerate(d['choices']):
      v=[r[i] for r in d['scores']]
      assert v[sel]>=max(v)-1.e-12
    return d
   old=load('half_sb/'+x+'/'+t+'/selection.json')
   slots={};room=set()
   for m in ORDER:
    for b in [4,16,32]:
     if tag=='tight' and b==32 and m in ['fedex','fedotab']:continue
     name=m+str(b)
     if tag=='wide' and b==16 and m=='fedsb':
      slots[name]=old['choices'][1];room.add(int(old['cap']))
      continue
     if tag=='wide' and b==32:
      d=load('totalcap/'+x+'/'+t+'/choice/'+m+'.json')
     else:
      z=('delta_transport'if tag=='wide'else'narrow_cap')
      d=load(f'{z}/{x}/{t}/{m}/{b}/locked.json')
      assert d['bits']==b
     assert d['method']==m
     slots[name]=int(d['choice']);room.add(int(d['cap']))
   assert len(room)==1 and len(slots)==(18 if tag=='wide'else 16)
   if tag=='tight' and old['choices'][0]!=slots['fedsb16']:slots['window']=old['choices'][0]
   out[x+'_'+t]={'cap':room.pop(),'rates':slots}
 return out
def rendered(base,tag):
 return json.dumps(derive(base,tag),sort_keys=True,indent=1)+'\n'
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('root',type=Path)
 p.add_argument('band',choices=['wide','tight'])
 p.add_argument('--scripts',type=Path)
 a=p.parse_args()
 text=rendered(a.root/'analysis',a.band)
 dest=(a.scripts or a.root/'scripts')/('carry_'+a.band+'.json')
 if not dest.exists():dest.write_bytes(text.encode())
 assert dest.read_text()==text
 print('Verified all original choices',dest.name)