// Direct packet-space gain enclosure for the fixed binary64 inputs in reference.narrowed.
// Build with -frounding-math -ffp-contract=off -fno-fast-math. No reassociation or FMA.
// Only intervals of definite sign may short-circuit the original MPFR routine.
#include <cmath>
#include <cfenv>
#include <limits>
#include <algorithm>
#include <xmmintrin.h>
#pragma STDC FENV_ACCESS ON
struct Mode {
 fenv_t env; unsigned csr; bool ok;
 Mode():csr(_mm_getcsr()),ok(false){
   fegetenv(&env);
   _mm_setcsr(csr & ~(0x8040u)); // gradual underflow, including input
   ok=fesetround(FE_DOWNWARD)==0 && fegetround()==FE_DOWNWARD;
 }
 ~Mode(){fesetenv(&env); _mm_setcsr(csr);}
};
struct I { double lo,hi; };
static inline I point(double a){return {a,a};}
static inline I plusi(I a,I b){return {a.lo+b.lo,-((-a.hi)+(-b.hi))};}
static inline I neg(I a){return {-a.hi,-a.lo};}
static inline I times(I a,double x){
 if(x>=0.)return {a.lo*x,-((-a.hi)*x)};
 return {a.hi*x,-((-a.lo)*x)};
}
static inline I both(I a,I b){
 I l=times(a,b.lo),h=times(a,b.hi);
 return {std::min(l.lo,h.lo),std::max(l.hi,h.hi)};
}
static inline bool good(I a){return std::isfinite(a.lo)&&std::isfinite(a.hi)&&a.lo<=a.hi;}
extern "C" int itest(){
 Mode r;if(!r.ok||!std::numeric_limits<double>::is_iec559)return 0;
 volatile double x=1.,y=0x1p-54;
 I a=plusi(point(x),point(y)); I b=both(point(1.+0x1p-52),point(x+y*4));
 I c=times(point(0x1p-1022),y);
 return a.lo==x&&a.hi>x&&b.hi>b.lo&&c.lo==0.&&c.hi>0.;
}
// Coefficients for simultaneous changes. u_i is the original packet increment, z_i
// the packet correction. The sign convention is original error minus alternative error.
// score = sum_{i in changed and received} [ 2 <C-X,z_i> - sum_{j received}
//           2 <z_i,u_j> - sum_{j changed and received} <z_i,z_j> ].
extern "C" int fillbounds(const int* group,const int* pos,const double* q,const double* A,
 const double* old_l,const double* old_d,const double* new_l,const double* new_d,
 const double* X,const double* C,const double* W,I* coef){
 Mode mode;if(!mode.ok)return -1;
 for(int j=0;j<210;++j)coef[j]={0.,0.};
 for(int g=0;g<8;++g){
  int rec[41],k=0;bool has[10]={},ch[10]={};int any=0;
  for(int j=0;j<41;++j) if(group[j]==g){
   rec[k++]=j; has[pos[j]]=true;
   if(old_l[j]!=new_l[j]||old_d[j]!=new_d[j]){ch[pos[j]]=true;any=1;}
  }
  if(!any)continue;
  I tmp[210]={};
  for(int l=0;l<256;++l){
   I u[10][32]={},z[10][32]={};
   for(int jj=0;jj<k;++jj){
    int j=rec[jj],p=pos[j]; const double* a=q+j*32;
    I f={0.,0.};
    for(int j0=0;j0<32;++j0)f=plusi(f,times(point(X[(g*32+j0)*256+l]),a[j0]));
    I c=times(point(A[256*j+l]),old_l[j]);
    I t=plusi(c,times(f,-old_d[j]));
    bool diff=(old_l[j]!=new_l[j]||old_d[j]!=new_d[j]);
    I dz={0.,0.};
    if(diff){
     I dl=plusi(point(new_l[j]),point(-old_l[j]));
     I dd=plusi(point(old_d[j]),point(-new_d[j]));
     dz=plusi(times(dl,A[256*j+l]),both(dd,f));
    }
    for(int j0=0;j0<32;++j0){
     u[p][j0]=plusi(u[p][j0],times(t,a[j0]));
     if(diff)z[p][j0]=plusi(z[p][j0],times(dz,a[j0]));
    }
   }
   for(int i=0;i<10;++i) if(ch[i]){
    for(int j0=0;j0<32;++j0){
     int offset=(g*32+j0)*256+l;
     I y=plusi(point(C[offset]),point(-X[offset]));
     tmp[i]=plusi(tmp[i],times(both(y,z[i][j0]),2.));
    }
    for(int j=0;j<10;++j)if(has[j]){
     int r=10+10*i+j;I t=tmp[r];I e=tmp[r+100];
     for(int j0=0;j0<32;++j0){
      t=plusi(t,times(both(z[i][j0],u[j][j0]),-2.));
      if(ch[j])e=plusi(e,neg(both(z[i][j0],z[j][j0])));
     }
     tmp[r]=t;tmp[r+100]=e;
    }
   }
  }
  for(int i=0;i<210;++i){
   coef[i]=plusi(coef[i],times(tmp[i],W[g]));
   if(!good(coef[i]))return -2;
  }
 }
 return 0;
}
extern "C" int dotbounds(const I* coef,int mask,int selection, I *out){
 Mode mode;if(!mode.ok)return -1;
 int edited=mask&selection;I score={0.,0.};
 for(int i=0;i<10;++i)if(edited>>i&1){
  score=plusi(score,coef[i]);
  for(int j=0;j<10;++j)if(mask>>j&1){
   int o=10+10*i+j;
   score=plusi(score,coef[o]);
   if(edited>>j&1)score=plusi(score,coef[o+100]);
  }
 }
 if(!good(score))return -2;
 *out=score;return 0;
}