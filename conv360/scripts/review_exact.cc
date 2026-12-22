/* Exact enumeration at the declared binary64 interface. Compile as C++17 with GMP.
   This unit has no calls to training, decision, masking, interval or scoring code.
   All doubles are finite dyadic numbers. Convert to common integer units, with
   separate powers of two for buffers, directions, vector codes, gains and weights.
   E(v) is the weighted sum of squared residuals, minus the constant no-packet term.
   v is a TEN-digit ternary word (lost/base/candidate). Compare E(v) and E(v0)
   for all 1024 binary masks, including no reception.
*/
#include <gmp.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <array>
#include <memory>
namespace {
struct Num{
 mpz_t v;
 Num(){mpz_init(v);}
 Num(const Num&)=delete;
 Num& operator=(const Num&)=delete;
 ~Num(){mpz_clear(v);}
 void zero(){mpz_set_ui(v,0);}
 void set(double y,int k){mpz_set_d(v,std::ldexp(y,k));}
};
int denominator(const double *x,int n){
 int mx=0;
 for(int j=0;j<n;j++){
  double a=x[j];if(!std::isfinite(a))return 1200;if(a==0.)continue;
  int k;std::frexp(a,&k);mx=std::max(mx,53-k);
 }
 return mx;
}
constexpr int N=41, D=256, H=10, R=32, G=8, M=1024, S=59049;
constexpr int off[10]={1,3,9,27,81,243,729,2187,6561,19683};
struct Triple{int hi,lo,rest,x,y,base;};
struct Scratch{
 Num X[G*R*D],Y[G*R*D],Q[N*R],A[N*D],WT[G],L[2*N*2],Z[2*N*D],U[S],V[20][20];
 Num a,b,c,d,f,gg,term,diff,zz,tmp;
 int tern[M];Triple link[S];
 signed char sign[S];
 Scratch(){
  for(int m=0;m<M;m++){
   tern[m]=0;
   for(int p=0;p<H;p++)if((m>>p)&1)tern[m]+=off[p];
  }
  for(int w=1;w<S;w++){
   int x=-1,y=-1,base=0,rest=w;
   for(int j=0,v=w;v;j++,v/=3){
    int dig=v%3;if(!dig)continue;
    base+=off[j];
    if(y>=0)continue;
    int idx=2*j+dig-1;
    if(x<0)x=idx;else y=idx;
    rest-=dig*off[j];
   }
   int a=w-(1+x%2)*off[x/2];
   int b=y<0?0:w-(1+y%2)*off[y/2];
   link[w]={a,b,rest,x,y,base};
  }
 }
 void dot(Num& z,const Num *v,const Num *w,int n){
  z.zero();
  for(int k=0;k<n;k++)mpz_addmul(z.v,v[k].v,w[k].v);
 }
 int solve(const double *pred,const double *tar,const double *weights,const int *block,
            const int *pos,const double *q,const double *deq,const double *theta,
            const int *trial,int ns,int *bad,int *first,int *bits){
  int dA=denominator(deq,N*D),dX=std::max({dA,denominator(pred,G*R*D),denominator(tar,G*R*D)}),
      dQ=denominator(q,N*R),dW=denominator(weights,G),dL=denominator(theta,4*N);
  if(std::max({dA,dX,dQ,dW,dL})>512)return -1;
  int dZ=dX+dQ+dL,dO=dQ+dZ;
  // The checked numeric range keeps conversion with ldexp exact in binary64.
  auto init=[](Num*dst,const double *src,int n,int shift){
   for(int j=0;j<n;j++){
    double val=std::ldexp(src[j],shift);
    if(!std::isfinite(val)||std::trunc(val)!=val||std::ldexp(val,-shift)!=src[j])return false;
    mpz_set_d(dst[j].v,val);
   }
   return true;
  };
  if(!init(X,pred,G*R*D,dX)||!init(Y,tar,G*R*D,dX)||!init(Q,q,N*R,dQ)||
     !init(A,deq,N*D,dA)||!init(WT,weights,G,dW)||!init(L,theta,N*4,dL))return -2;
  for(auto& row:V)for(auto& zz:row)zz.zero();
  // Direct projections into the transmitted basis at the FORWARD cache state.
  for(int j=0;j<N;j++){
   int g=block[j],p=pos[j];if(g<0||g>=G||p<0||p>=H)return -3;
   for(int k=0;k<D;k++){
    a.zero();b.zero();
    for(int r=0;r<R;r++){
     int o=(g*R+r)*D+k;
     mpz_addmul(a.v,Q[j*R+r].v,X[o].v);
     mpz_addmul(b.v,Q[j*R+r].v,Y[o].v);
    }
    mpz_sub(diff.v,a.v,b.v);
    for(int branch=0;branch<2;branch++){
     int i=branch*N+j;
     Num& z=Z[i*D+k];
     mpz_mul(z.v,L[2*i].v,A[j*D+k].v);
     mpz_mul_2exp(z.v,z.v,dQ+dX-dA);
     mpz_submul(z.v,L[2*i+1].v,a.v);
     // 2 <X-C, increment>. Accumulate as an integral numerator.
     mpz_mul(tmp.v,z.v,diff.v);
     mpz_mul_2exp(tmp.v,tmp.v,dO-dX+1);
     int x=2*p+branch;
     mpz_addmul(V[x][x].v,tmp.v,WT[g].v);
    }
   }
  }
  // Cross-products of full (not delta) packet increments. Sum each pair
  // once; account for both record orders with factor two for off-diagonals.
  for(int j=0;j<N;j++)for(int k=j;k<N;k++){
   if(block[j]!=block[k])continue;
   dot(gg,Q+j*R,Q+k*R,R);
   mpz_mul(gg.v,gg.v,WT[block[j]].v);
   if(j!=k)mpz_mul_2exp(gg.v,gg.v,1);
   for(int bj=0;bj<2;bj++)for(int bk=0;bk<2;bk++){
    if(pos[j]==pos[k]&&bj!=bk)continue;
    int x=pos[j]*2+bj,y=pos[k]*2+bk;
    if(x>y)std::swap(x,y);
    dot(term,Z+(bj*N+j)*D,Z+(bk*N+k)*D,D);
    mpz_addmul(V[x][y].v,term.v,gg.v);
   }
  }
  U[0].zero();sign[0]=0;
  int maxbits=0;
  for(int w=1;w<S;w++){
   const Triple &p=link[w];
   if(p.y<0)mpz_set(U[w].v,V[p.x][p.x].v);
   else{
    // For a quadratic energy, remove one of two active packets at a time,
    // subtract their common remainder, and restore their mutual product.
    mpz_add(U[w].v,U[p.hi].v,U[p.lo].v);
    mpz_sub(U[w].v,U[w].v,U[p.rest].v);
    mpz_add(U[w].v,U[w].v,V[p.x][p.y].v);
   }
   int cmp=mpz_cmp(U[w].v,U[p.base].v);
   sign[w]=(cmp>0)-(cmp<0);
   maxbits=std::max(maxbits,(int)mpz_sizeinbase(U[w].v,2));
  }
  for(int k=0;k<ns;k++){
   int s=trial[k];if(s<=0||s>=M)return -4;
   int count=0,v=-1;
   for(int mask=0;mask<M;mask++){
    int z=tern[mask]+tern[mask&s];
    if(sign[z]>0){count++;if(v<0)v=mask;}
   }
   bad[k]=count;first[k]=v;
  }
  bits[0]=maxbits;bits[1]=dW+2*dO;return 0;
 }
};
}
extern "C" int enumerate_exact(const double *x,const double *t,const double *w,const int *g,
 const int *p,const double *q,const double *a,const double *gain,const int *test,int ns,
 int *nfail,int *witness,int *precision){
 static thread_local Scratch mem;
 return mem.solve(x,t,w,g,p,q,a,gain,test,ns,nfail,witness,precision);
}
