"""Multilingual intent setting. No utterance ID crosses training/calibration/testing."""
from common import *
MODEL=R.parent/'model'
O=D
import tarfile,collections,re,unicodedata
from tokenizers import Tokenizer
LOCALES=['en-US','es-ES','zh-CN']
def clean(u):return ' '.join(unicodedata.normalize('NFKC',u).casefold().split())
def key(i):return hashlib.blake2s(('massive_190_'+str(i)).encode()).hexdigest()
def build():
    p=D/'massive11.tar.gz'
    assert sha(p)==json.loads((D/'massive11.json').read_text('utf8'))['sha']
    frames={}
    with tarfile.open(p) as z:
        for loc in LOCALES:
            pool=(json.loads(r) for r in z.extractfile(f'1.1/data/{loc}.jsonl'))
            # Never retain worker IDs or annotations.
            frames[loc]={r['id']:(r['partition'],r['intent'],r['utt']) for r in pool}
    L=frames[LOCALES[0]]
    assert all(set(f)==set(L) for f in frames.values())
    intents=sorted(set(t[1] for t in L.values()))
    assert len(intents)==60
    seen=set();roles=collections.Counter()
    out=[];drops=collections.Counter()
    # Do not let future labels, text or availability choose the training subset.
    for split in ['train','dev','test']:
        ids=sorted([i for i in L if L[i][0]==split],key=key)
        for nth,i in enumerate(ids):
            for x in frames.values():assert x[i][:2]==L[i][:2]
            if split=='train':r=0 if nth<5500 else 1
            else:r=2 if split=='dev' else 3
            if r==0:j=0
            elif r==1:j=1+nth%2
            else:j=1+nth%2
            s,y,u=frames[LOCALES[j]][i]
            text=clean(u)
            if text in seen or len(text)<1:
                drops[split]+=1;continue
            seen.add(text)
            out.append((i,r,j,intents.index(y),u))
            roles[(r,j)]+=1
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    X=np.zeros((len(out),32),'i4')
    meta=[];lens=[]
    for j,(i,r,locale,y,u) in enumerate(out):
        ids=tok.encode(u.strip(),add_special_tokens=False).ids
        end=tok.encode('\nIntent:',add_special_tokens=False).ids
        lens.append(len(ids)+len(end))
        seq=ids[:32-len(end)]+end
        X[j,:len(seq)]=seq
        meta.append([int(i),r,locale,y,len(seq)])
    Z=np.array(meta,'i4')
    assert len(set(Z[:,0]))==len(Z)
    targets=np.full(len(X),-1,dtype=int)
    # Simulated federated devices grouped by language. Balanced by size, preference skew.
    rng=np.random.default_rng(1789)
    for j in [1,2]:
        rows=np.flatnonzero((Z[:,1]==1)&(Z[:,2]==j))
        prior=rng.dirichlet(np.full(32,.35),size=60)
        counts=np.zeros(32,'i')
        for k in rng.permutation(rows):
            weight=prior[Z[k,3]]*(counts<np.ceil(len(rows)/32))
            a=rng.choice(32,p=weight/weight.sum())
            counts[a]+=1;targets[k]=a+(j-1)*32
        assert min(counts)>0
    q=O/'intent.npz'
    if q.exists():
        old=load(q)
        for k,v in [('X',X),('meta',Z),('client',targets)]:np.testing.assert_array_equal(old[k],v)
    else:pathsave(q,X=X,meta=Z,client=targets,intents=intents,locales=LOCALES)
    stats=dict(counts={str(k):v for k,v in roles.items()},roles=['source','federated','dev','test'],
               dropped=dict(drops),n=len(X),truncated=int((np.array(lens)>32).sum()),sha=sha(q),clients=64,
               classes=[int(len(np.unique(Z[Z[:,1]==r,3]))) for r in range(4)])
    write_stats(O/'intent.json',stats)
    print(stats)
if __name__=='__main__':build()
