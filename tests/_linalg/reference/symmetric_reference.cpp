// Evaluation-only selected-triangle eigen and signed spectral pseudoinverse.
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <limits>
#ifdef USE_LAPACK
#include <lapacke.h>
#else
#include <Eigen/Eigenvalues>
#endif

template<class T> int run(int n,T tol,bool lower){
 std::vector<T>a(n*n),w(n),inv(n*n);int info=0;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)std::cin>>a[i+j*n];
#ifdef USE_LAPACK
 if constexpr(sizeof(T)==4) info=LAPACKE_ssyevd(LAPACK_COL_MAJOR,'V',lower?'L':'U',n,a.data(),n,w.data());
 else info=LAPACKE_dsyevd(LAPACK_COL_MAJOR,'V',lower?'L':'U',n,a.data(),n,w.data());
#else
 using M=Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>;
 Eigen::Map<M> mat(a.data(),n,n);M symmetric;
 if(lower)symmetric=mat.template selfadjointView<Eigen::Lower>();else symmetric=mat.template selfadjointView<Eigen::Upper>();
 T scale=symmetric.cwiseAbs().maxCoeff();if(scale==0)scale=1;
 Eigen::SelfAdjointEigenSolver<M> f(symmetric/scale);info=f.info()!=Eigen::Success;
 mat=f.eigenvectors();for(int i=0;i<n;i++)w[i]=f.eigenvalues()(i)*scale;
#endif
 T largest=0;for(T v:w)largest=std::max(largest,std::abs(v));T cutoff=tol*largest;int rank=0;
 for(T v:w)if(std::abs(v)>cutoff)rank++;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)for(int k=0;k<n;k++)if(std::abs(w[k])>cutoff)inv[i+j*n]+=(a[i+k*n]*a[j+k*n])/w[k];
 std::cout<<info<<' '<<rank<<'\n'<<std::setprecision(std::numeric_limits<T>::max_digits10);
 for(T v:w)std::cout<<v<<' ';std::cout<<'\n';
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)std::cout<<a[i+j*n]<<' ';std::cout<<'\n';
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)std::cout<<inv[i+j*n]<<' ';std::cout<<'\n';return 0;
}
int main(){int bits,n,lower;double tol;std::cin>>bits>>n>>tol>>lower;if(n<1||n>1024)return 2;return bits==32?run<float>(n,float(tol),lower):run<double>(n,tol,lower);}
