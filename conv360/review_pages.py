"""Typeset the paired checks with their vector figures and source tables."""
from review_figures import *
import shutil,subprocess,tempfile
import pymupdf as fitz
F=OUT;panels=[]
def whole(x):
 assert int(float(x))==float(x)
 return f'{int(float(x)):,}'.replace(',',r'\,')
def prec(x):return f'{x:.2f}'
def signed(x):return f'{x:+.3f}'.replace('-',r'$-$')
preamble=r"""\RequirePackage{fix-cm}
\documentclass[10pt]{article}
\usepackage[paperwidth=8.27in,paperheight=11.69in,top=.47in,bottom=.47in,textwidth=7.16in]{geometry}
\usepackage{fontspec,xeCJK,graphicx,booktabs,xcolor,hyperref}
\setmainfont{Times New Roman}
\setCJKmainfont[BoldFont=SimHei]{SimSun}
\setCJKsansfont{SimHei}
\hypersetup{hidelinks,pdftitle={FedTwinCast 逐台保护、通信成本与交叉消融},pdfauthor={FedTwinCast},bookmarksnumbered}
\pagestyle{empty}\setlength\parindent{0pt}
\definecolor{ftc}{HTML}{204786}
\definecolor{textink}{HTML}{172C40}
\definecolor{noteink}{HTML}{374F62}
\definecolor{lineink}{HTML}{A8B9C8}
\definecolor{cool}{HTML}{1A6C6C}
\newcommand{\startplate}[4]{%
\pdfbookmark[0]{#1 #2}{p#1}%
{\color{ftc}\fontsize{10.3}{12.6}\selectfont\bfseries FedTwinCast\quad\color{noteink}\mdseries #3\hfill #1\par}
\vspace{3pt}{\color{lineink}\hrule height .55pt}\vspace{7pt}
{\color{textink}\fontsize{16}{20}\selectfont\bfseries #2\par}
\vspace{3.8pt}{\color{textink}\fontsize{10.2}{14.5}\selectfont #4\par}}
\newcommand{\panel}[3]{\par\vfill\vspace{6pt}{\color{ftc}\bfseries\fontsize{10.1}{12.9}\selectfont #1\par}\vspace{4.5pt}%
\noindent\includegraphics[width=\textwidth]{ReviewCharts/#2.pdf}\par\vspace{3.5pt}%
{\color{noteink}\fontsize{9.3}{12.5}\selectfont #3\par}}
\newcommand{\desc}[1]{\par\vfill\vspace{7pt}{\color{lineink}\hrule height .40pt}\vspace{3pt}
{\color{noteink}\fontsize{9.2}{12.2}\selectfont #1\par}}
\newcommand{\ttop}[1]{\par\vfill\vspace{7pt}{\color{ftc}\bfseries\fontsize{10.1}{13}\selectfont #1\par}\vspace{3pt}}
\begin{document}
"""
pages=[];used=set()
def header(title,part,desc):
 id=f'R{len(pages)+1:02d}'
 pages.append([r'\startplate{'+id+'}{'+title+'}{'+part+'}{'+desc+'}'])
def panel(f,title,sub):
 assert (F/(f+'.pdf')).is_file(),f
 pages[-1].append(r'\panel{'+title+'}{'+f+'}{'+sub+'}')
 used.add(f)
def note(u):pages[-1].append(r'\desc{'+u+'}')
def grid(title,fields,dat,small=9.3):
 n=len(fields);assert all(len(u)==n for u in dat)
 def row(v):
  out=' & '.join(map(str,v))+r'\\'
  if v[0]=='FedTwinCast':
   out=' & '.join(r'\textcolor{ftc}{\textbf{'+str(e)+'}}' for e in v)+r'\\'
  return out
 x=[r'\ttop{'+title+'}',r'{\color{textink}\fontsize{'+str(small)+'}{'+str(small+2.2)+r'}\selectfont\renewcommand{\arraystretch}{1.04}\setlength{\tabcolsep}{2pt}',r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l'+'r'*(n-1)+r'@{}}\toprule',row(fields),r'\midrule']
 x.extend(row(r) for r in dat)
 x.append(r'\bottomrule\end{tabular*}\par}')
 pages[-1].append('\n'.join(x))

