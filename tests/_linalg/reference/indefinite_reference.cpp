// Evaluation-only SYSV and independent Eigen FullPivLU on symmetric inputs.
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <limits>
#ifdef USE_LAPACK
#include <lapacke.h>
#else
#include <Eigen/LU>
#endif

template<class T> int run(int n,int rhs,bool lower){
 std::vector<T>a(n*n),b(n*rhs);int info=0;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)std::cin>>a[i+j*n];
 for(int i=0;i<n;i++)for(int j=0;j<rhs;j++)std::cin>>b[i+j*n];
#ifdef USE_LAPACK
 std::vector<int>p(n);
 if constexpr(sizeof(T)==4)info=LAPACKE_ssysv(LAPACK_COL_MAJOR,lower?'L':'U',n,rhs,a.data(),n,p.data(),b.data(),n);
 else info=LAPACKE_dsysv(LAPACK_COL_MAJOR,lower?'L':'U',n,rhs,a.data(),n,p.data(),b.data(),n);
#else
 using M=Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>;
 Eigen::Map<M> mat(a.data(),n,n),right(b.data(),n,rhs);M sym;
 if(lower)sym=mat.template selfadjointView<Eigen::Lower>();else sym=mat.template selfadjointView<Eigen::Upper>();
 T scale=sym.cwiseAbs().maxCoeff();if(scale==0)scale=1;
 Eigen::FullPivLU<M> f(sym/scale);f.setThreshold(0);
 if(f.rank()!=n)info=1;else{M solution=f.solve(right/scale);right=solution;}
#endif
 std::cout<<info<<'\n'<<std::setprecision(std::numeric_limits<T>::max_digits10);
 if(!info)for(int i=0;i<n;i++)for(int j=0;j<rhs;j++)std::cout<<b[i+j*n]<<' ';
 std::cout<<'\n';return 0;
}
int main(){int bits,n,rhs,lower;std::cin>>bits>>n>>rhs>>lower;if(n<1||n>1024||rhs<1)return 2;return bits==32?run<float>(n,rhs,lower):run<double>(n,rhs,lower);}
