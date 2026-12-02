// Evaluation-only GELSD/GELSY and independent Eigen COD/SVD solution drivers.
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#ifdef USE_LAPACK
#include <lapacke.h>
#else
#include <Eigen/QR>
#include <Eigen/SVD>
#endif

template<class T> int run(int m,int n,int nrhs,T rtol,const std::string& op){
 int k=std::min(m,n),ld=std::max(m,n),rank=0,info=0;
 std::vector<T>a(m*n),b(ld*nrhs),s(k);
 for(int i=0;i<m;i++)for(int j=0;j<n;j++)std::cin>>a[i+j*m];
 for(int i=0;i<m;i++)for(int j=0;j<nrhs;j++)std::cin>>b[i+j*ld];
#ifdef USE_LAPACK
 if(op=="cod"){
  std::vector<int> p(n);
  if constexpr(sizeof(T)==4) info=LAPACKE_sgelsy(LAPACK_COL_MAJOR,m,n,nrhs,a.data(),m,b.data(),ld,p.data(),rtol,&rank);
  else info=LAPACKE_dgelsy(LAPACK_COL_MAJOR,m,n,nrhs,a.data(),m,b.data(),ld,p.data(),rtol,&rank);
 }else{
  if constexpr(sizeof(T)==4) info=LAPACKE_sgelsd(LAPACK_COL_MAJOR,m,n,nrhs,a.data(),m,b.data(),ld,s.data(),rtol,&rank);
  else info=LAPACKE_dgelsd(LAPACK_COL_MAJOR,m,n,nrhs,a.data(),m,b.data(),ld,s.data(),rtol,&rank);
 }
#else
 using M=Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>;
 Eigen::Map<M> mat(a.data(),m,n);
 M right(m,nrhs);for(int i=0;i<m;i++)for(int j=0;j<nrhs;j++)right(i,j)=b[i+j*ld];
 T scale=mat.cwiseAbs().maxCoeff();if(scale==0)scale=1;
 M x;
 if(op=="cod"){
  Eigen::CompleteOrthogonalDecomposition<M> f;f.setThreshold(rtol);f.compute(mat/scale);rank=f.rank();x=f.solve(right/scale);
 }else{
  Eigen::JacobiSVD<M> f(mat/scale,Eigen::ComputeThinU|Eigen::ComputeThinV);f.setThreshold(rtol);rank=f.rank();x=f.solve(right/scale);
 }
 for(int i=0;i<n;i++)for(int j=0;j<nrhs;j++)b[i+j*ld]=x(i,j);
#endif
 std::cout<<info<<' '<<rank<<'\n'<<std::setprecision(std::numeric_limits<T>::max_digits10);
 for(int i=0;i<n;i++)for(int j=0;j<nrhs;j++)std::cout<<b[i+j*ld]<<' ';
 std::cout<<'\n';return 0;
}
int main(int argc,char**argv){int bits,m,n,rhs;double tol;std::cin>>bits>>m>>n>>rhs>>tol;if(argc!=2||m<1||n<1||rhs<1)return 2;return bits==32?run<float>(m,n,rhs,float(tol),argv[1]):run<double>(m,n,rhs,tol,argv[1]);}
