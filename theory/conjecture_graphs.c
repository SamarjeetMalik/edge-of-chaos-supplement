/* Irregular graphs given as a file (n mu_max, then the n x n matrix). Run: ./gr SEED BURN LAYERS NU GRAPHFILE LINEAR
 * Prints chi - chi_lin(F) - 0.5 log mbar. Pair a LINEAR=1 run with the same seed and subtract to cut the noise at tiny NU.
 * Node-by-node storage: use for non-bipartite graphs only. Build: cc -O3 -o gr conjecture_graphs.c -lm */
/* independent check of chi - chi_lin - 0.5 log mbar on the 3-node path; full 3xF weights-as-written */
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
#define N 64
int main(int argc,char**argv){
  int seed=atoi(argv[1]); long burn=atol(argv[2]), L=atol(argv[3]); double nu=atof(argv[4]); int lin=atoi(argv[6]);
  static double A[N][N],H[N][F],v[N][F]; int n; double mu; FILE*fp=fopen(argv[5],"r"); if(!fp||fscanf(fp,"%d %lf",&n,&mu)!=2)return 1;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){if(fscanf(fp,"%lf",&A[i][j])!=1)return 1;}
  R r={{0x9E3779B97F4A7C15ULL*(seed+1),0xBF58476D1CE4E5B9ULL^seed,0x94D049BB133111EBULL+seed*7919,12345+seed},0,0};
  for(int i=0;i<50;i++)nx(&r);
  double gamF=0.5*(1.5-0.5772156649015329-log(3.0)); double g=exp(-2*gamF+nu), ss=sqrt(g/2), sn=ss/mu, isf=1/sqrt((double)F);
  for(int i=0;i<n;i++)for(int j=0;j<F;j++){H[i][j]=1;v[i][j]=gs(&r);}
  double acc=0,msum=0;
  for(long l=0;l<burn+L;l++){
    static double AH[N][F],Av[N][F],Z[N][F],U[N][F];
    for(int i=0;i<n;i++)for(int j=0;j<F;j++){double a=0,b=0;for(int k=0;k<n;k++){a+=A[i][k]*H[k][j];b+=A[i][k]*v[k][j];}AH[i][j]=a;Av[i][j]=b;Z[i][j]=0;U[i][j]=0;}
    for(int k=0;k<F;k++)for(int j=0;j<F;j++){double ws=gs(&r)*isf*ss,wn=gs(&r)*isf*sn;
      for(int i=0;i<n;i++){Z[i][j]+=H[i][k]*ws+AH[i][k]*wn;U[i][j]+=v[i][k]*ws+Av[i][k]*wn;}}
    double n2=0,m=0;
    for(int i=0;i<n;i++)for(int j=0;j<F;j++){double t=lin?0:tanh(Z[i][j]),d=1-t*t;H[i][j]=lin?1:t;v[i][j]=d*U[i][j];n2+=v[i][j]*v[i][j];m+=d*d;}
    double nn=sqrt(n2);for(int i=0;i<n;i++)for(int j=0;j<F;j++)v[i][j]/=nn;
    if(l>=burn){acc+=log(nn);msum+=m/(n*F);}
  }
  printf("%.10g\n",acc/L-(0.5*log(g)+gamF)-0.5*log(msum/L));
}
