/* Why Conjecture 1 excludes bipartite graphs (3-node path, tanh, F = 6).
 * The tangent is stored in the two top eigen-blocks, so rounding cannot couple them. (Storing it node by node
 * lets rounding couple the two equal-gain blocks, which adds a spurious +1.3e-3 per layer in a linear network.)
 * Build: cc -O3 -o c conjecture_counterexample.c -lm
 * Run:   ./c SEED BURN LAYERS NU 0 LINEAR      paper: seeds 1..16, BURN 4000000, LAYERS 40000000, NU 0.001 and 0.02, LINEAR 0
 *        LINEAR = 1 is the null control: it must give zero.
 * Prints: chi - chi_lin(F) - 0.5 log mbar (positive means the bound is violated), then chi. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#define F 6
typedef struct{uint64_t s[4];int have;double spare;}R;
static inline uint64_t rot(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(R*r){uint64_t*s=r->s,res=rot(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rot(s[3],45);return res;}
static inline double un(R*r){return (nx(r)>>11)*0x1.0p-53;}
static double gs(R*r){ if(r->have){r->have=0;return r->spare;} double u,v,q; do{u=2*un(r)-1;v=2*un(r)-1;q=u*u+v*v;}while(q>=1||q==0); double m=sqrt(-2*log(q)/q); r->spare=v*m;r->have=1; return u*m; }
int main(int argc,char**argv){
  int seed=atoi(argv[1]); long burn=atol(argv[2]), L=atol(argv[3]); double nu=atof(argv[4]); int ring=atoi(argv[5]);
  R r={{0x9E3779B97F4A7C15ULL*(seed+1),0xBF58476D1CE4E5B9ULL^seed,0x94D049BB133111EBULL+seed*7919,12345+seed},0,0};
  for(int i=0;i<50;i++)nx(&r);
  int A[3][3]={{0,1,0},{1,0,1},{0,1,0}}; double mu2=2; 
  if(ring){ for(int i=0;i<3;i++)for(int j=0;j<3;j++)A[i][j]=(i!=j); mu2=4; } /* triangle control: regular, non-bipartite */
  double psi3=1.5-0.5772156649015329; /* digamma(3) */
  double gamF=0.5*(psi3-log(3.0));
  double glin=exp(-2*gamF), g=glin*exp(nu), ss=sqrt(g/2), sn=ss/sqrt(mu2);
  /* state per node; tangent stored in eigen-blocks y+ and y- so no cancellation can leak between them */
  double H[3][F],yp[F],ym[F]; int lin=atoi(argv[6]);
  for(int i=0;i<3;i++)for(int j=0;j<F;j++)H[i][j]=1;
  for(int j=0;j<F;j++){yp[j]=gs(&r);ym[j]=gs(&r);}
  double acc=0,msum=0,lq=0,minlq=0; const double isf=1/sqrt((double)F), r2=sqrt(2.0);
  for(long l=0;l<burn+L;l++){
    double Zc[F]={0},Zl[F]={0},up[F]={0},um[F]={0};
    for(int k=0;k<F;k++)for(int j=0;j<F;j++){
      double ws=gs(&r)*isf*ss, wn=gs(&r)*isf*sn;
      Zl[j]+=H[0][k]*ws+H[1][k]*wn; Zc[j]+=H[1][k]*ws+2*H[0][k]*wn;   /* leaves identical */
      up[j]+=yp[k]*(ws+r2*wn); um[j]+=ym[k]*(ws-r2*wn);
    }
    double n2=0,m=0,q=0;
    for(int j=0;j<F;j++){
      double tl=lin?Zl[j]:tanh(Zl[j]), tc=lin?Zc[j]:tanh(Zc[j]);
      H[0][j]=H[2][j]=tl; H[1][j]=tc; q+=(2*tl*tl+tc*tc)/3/F;
      double dl=lin?0:tl*tl, dc=lin?0:tc*tc, s=(dc+dl)/2, t=(dc-dl)/2;
      double a=(1-s)*up[j]+t*um[j], b=t*up[j]+(1-s)*um[j];
      yp[j]=a; ym[j]=b; n2+=a*a+b*b; m+=2*(1-dl)*(1-dl)+(1-dc)*(1-dc);
    }
    double n=sqrt(n2); for(int j=0;j<F;j++){yp[j]/=n;ym[j]/=n;}
    if(lin){for(int i=0;i<3;i++)for(int j=0;j<F;j++)H[i][j]=1;}
    if(l>=burn){acc+=log(n);msum+=m/(3*F); if((l&1023)==0){double x=log10(q+1e-320); lq+=x; if(x<minlq)minlq=x;}}
  }
  fprintf(stderr,"mean log10 q %.2f min %.1f\n",lq/(L/1024.0),minlq);
  double chi=acc/L, mbar=msum/L, chilin=0.5*log(g)+gamF;
  printf("%.10g %.10g\n", chi-chilin-0.5*log(mbar), chi);
}
