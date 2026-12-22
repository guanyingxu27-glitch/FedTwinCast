"""Regenerate all post-review plates in a fresh directory from long-form CSVs."""
from pathlib import Path
import argparse,os,sys,shutil,subprocess
p=argparse.ArgumentParser()
p.add_argument('tables',type=Path,help='Folder containing the review CSV files')
p.add_argument('output',type=Path,help='New, non-existing folder')
p.add_argument('--pdf-only',action='store_true')
p.add_argument('--report',action='store_true')
p.add_argument('--alternative-font',action='store_true')
a=p.parse_args()
if not __debug__ or os.getenv('PYTHONOPTIMIZE'):raise ValueError('Assertions required')
home=Path(__file__).resolve().parents[1]
src=home/'conv360'
out=a.output.resolve()
assert not out.exists(),out
data=a.tables.resolve()
assert data.is_dir() and not out.is_relative_to(data)
assert (data/'repeat_primary.csv').is_file() and (data/'window_summary.csv').is_file()
assert (data/'noack_cells.csv').is_file() and (data/'receiver_summary.csv').is_file()
out.mkdir(parents=True)
t=out/'tables/review';t.mkdir(parents=True)
for csv in data.glob('*.csv'):
 if csv.stem!='fig8_lower':shutil.copyfile(csv,t/csv.name)
for name in ('client_class_counts.npz','final_class_counts.npz'):shutil.copyfile(data/name,t/name)
for script in src.glob('*.py'):shutil.copyfile(script,out/script.name)
(out/'scripts').mkdir()
for s in (src/'scripts').glob('review*'):shutil.copyfile(s,out/'scripts'/s.name)
(out/'outputs').mkdir()
env=dict(os.environ,MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def execute(*args):
 subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=out,env=env,check=True)
execute(str(home/'tools/check_review.py'),str(t))
for f in sorted(out.glob('review_fig*.py')):
 execute(f.name,'--write-index',*(['--preview']if a.pdf_only else []),*(['--alternative-font']if a.alternative_font else []))
plots=out/'outputs/ReviewCharts'
assert len(list(plots.glob('R*.pdf')))==46 and (plots/'S08-Terminals.pdf').is_file()
if not a.pdf_only:
 for suffix in ('svg','png'):
  assert len(list(plots.glob('*.'+suffix)))==47
idx=out/'outputs/ReviewSources'
assert {v.stem for v in idx.glob('*.json')}=={v.stem for v in plots.glob('*.pdf')}
if a.report:execute('review_report.py')
print('Rebuilt in',plots)
