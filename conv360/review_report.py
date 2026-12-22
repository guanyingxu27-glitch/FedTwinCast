from review_pages import *
def main():
 assert ROOT.resolve()==ROOT and OUT.parent.resolve()==OUT.parent
 import sys,importlib
 for i in range(1,int(sys.argv[1]) + 1 if len(sys.argv)>1 else 4):
  m=importlib.import_module('review_pages_'+str(i))
  getattr(m,'group'+str(i))()
 assert len(used)==len(pages)*2
 text=preamble+'\n\\newpage\n'.join('\n'.join(p) for p in pages)+'\n\\end{document}\n'
 with tempfile.TemporaryDirectory(prefix='ftc_audit_') as tmp:
  p=Path(tmp);(p/'ReviewCharts').mkdir()
  for f in used:shutil.copyfile(F/(f+'.pdf'),p/'ReviewCharts'/(f+'.pdf'))
  (p/'study.tex').write_text(text,encoding='utf8')
  for _ in range(2):
   r=subprocess.run(['xelatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode','study.tex'],cwd=p,capture_output=True,timeout=120)
   if r.returncode:print(r.stdout.decode('utf8','replace')[-950:]);raise SystemExit(1)
  flags=[x for x in (p/'study.log').read_text(encoding='utf8',errors='replace').splitlines()if any(w in x for w in ['Overfull','Missing character','Font Warning','undefined references'])]
  print('TeX',flags,flush=True)
  dest=OUT.parent/('FedTwinCast-Review.pdf' if len(sys.argv)==1 else 'review-check.pdf');assert dest.resolve()==dest
  with fitz.open(p/'study.pdf') as d:
   print('Review pages',len(d))
   for i,a in enumerate(d):
    print(i+1,len(a.get_text()),len(a.get_images()),len(a.get_drawings()))
    assert not a.get_images() and '??' not in a.get_text()
   assert len(d)==len(pages) and not flags
  shutil.copyfile(p/'study.pdf',dest)
  dest.with_suffix('.tex').write_bytes((p/'study.tex').read_bytes())
if __name__=='__main__':main()
