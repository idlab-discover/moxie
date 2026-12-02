// Evaluation-only factor-based log determinants: no determinant products.
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#ifdef USE_LAPACK
#include <lapacke.h>
#else
#include <Eigen/LU>
#include <Eigen/Cholesky>
#endif

template<class T> int run(int n,bool lower,bool spd){
 std::vector<T>a(n*n);for(int i=0;i<n;i++)for(int j=0;j<n;j++)std::cin>>a[i+j*n];
 int info=0,sign=1;double total=0;
#ifdef USE_LAPACK
 std::vector<int>p(n);
 if(spd){
  if constexpr(sizeof(T)==4)info=LAPACKE_spotrf(LAPACK_COL_MAJOR,lower?'L':'U',n,a.data(),n);
  else info=LAPACKE_dpotrf(LAPACK_COL_MAJOR,lower?'L':'U',n,a.data(),n);
  if(!info)for(int i=0;i<n;i++)total+=2*std::log(double(a[i+i*n]));
 }else{
  if constexpr(sizeof(T)==4)info=LAPACKE_ssytrf(LAPACK_COL_MAJOR,lower?'L':'U',n,a.data(),n,p.data());
  else info=LAPACKE_dsytrf(LAPACK_COL_MAJOR,lower?'L':'U',n,a.data(),n,p.data());
  if(info>0){sign=0;total=-std::numeric_limits<double>::infinity();info=0;}
  else for(int k=0;k<n;){
   if(p[k]>0){double d=a[k+k*n];sign*=d<0?-1:1;total+=std::log(std::abs(d));k++;}
   else{double x=a[k+k*n],y=lower?a[k+1+k*n]:a[k+(k+1)*n],z=a[k+1+(k+1)*n];double scale=std::max(std::abs(x),std::max(std::abs(y),std::abs(z)));double d=(x/scale)*(z/scale)-(y/scale)*(y/scale);sign*=d<0?-1:1;total+=2*std::log(scale)+std::log(std::abs(d));k+=2;}
  }
 }
#else
 using M=Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>;Eigen::Map<M> mat(a.data(),n,n);M sym;
 if(lower)sym=mat.template selfadjointView<Eigen::Lower>();else sym=mat.template selfadjointView<Eigen::Upper>();
 if(spd){Eigen::LLT<M>f(sym);info=f.info()!=Eigen::Success;if(!info)for(int i=0;i<n;i++)total+=2*std::log(double(f.matrixLLT()(i,i)));}
 else{Eigen::FullPivLU<M>f(sym);f.setThreshold(0);if(f.rank()!=n){sign=0;total=-std::numeric_limits<double>::infinity();}
 else{sign=f.permutationP().determinant()*f.permutationQ().determinant();for(int i=0;i<n;i++){double d=f.matrixLU()(i,i);sign*=d<0?-1:1;total+=std::log(std::abs(d));}}}
#endif
 std::cout<<info<<' '<<sign<<' '<<std::setprecision(17)<<total<<'\n';return 0;
}
int main(int argc,char**argv){int bits,n,lower;std::cin>>bits>>n>>lower;if(n<1||n>1024||argc!=2)return 2;return bits==32?run<float>(n,lower,std::string(argv[1])=="spd"):run<double>(n,lower,std::string(argv[1])=="spd");}
