// Evaluation only: row-major text exchange, pinned LAPACK/Eigen source builds.
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <limits>
#include <cmath>
#ifdef USE_LAPACK
#include <lapacke.h>
#else
#include <Eigen/QR>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#endif

template<class T> int run(int m,int n,const std::string& op) {
    int k=std::min(m,n), info=0;
    std::vector<T>a(m*n),u(m*k),s(k),vt(k*n),q(m*k),r(k*n);
    std::vector<int>p(n);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++)std::cin>>a[i+j*m];
#ifdef USE_LAPACK
    if(op=="svd") {
        std::vector<T>superb(std::max(1,k-1));
        if constexpr(sizeof(T)==4) info=LAPACKE_sgesvd(LAPACK_COL_MAJOR,'S','S',m,n,a.data(),m,s.data(),u.data(),m,vt.data(),k,superb.data());
        else info=LAPACKE_dgesvd(LAPACK_COL_MAJOR,'S','S',m,n,a.data(),m,s.data(),u.data(),m,vt.data(),k,superb.data());
    } else {
        std::vector<T>tau(k);
        if constexpr(sizeof(T)==4) info=LAPACKE_sgeqp3(LAPACK_COL_MAJOR,m,n,a.data(),m,p.data(),tau.data());
        else info=LAPACKE_dgeqp3(LAPACK_COL_MAJOR,m,n,a.data(),m,p.data(),tau.data());
        for(int i=0;i<k;i++)for(int j=i;j<n;j++)r[i+j*k]=a[i+j*m];
        for(int j=0;j<n;j++)--p[j];
        if constexpr(sizeof(T)==4) info=LAPACKE_sorgqr(LAPACK_COL_MAJOR,m,k,k,a.data(),m,tau.data());
        else info=LAPACKE_dorgqr(LAPACK_COL_MAJOR,m,k,k,a.data(),m,tau.data());
        for(int i=0;i<m*k;i++)q[i]=a[i];
    }
#else
    using M=Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>;
    Eigen::Map<M> mat(a.data(),m,n);
    if(op=="svd") {
        Eigen::JacobiSVD<M> f(mat,Eigen::ComputeThinU|Eigen::ComputeThinV);
        info=f.info()!=Eigen::Success;
        Eigen::Map<M>(u.data(),m,k)=f.matrixU();
        Eigen::Map<M>(vt.data(),k,n)=f.matrixV().transpose();
        for(int j=0;j<k;j++)s[j]=f.singularValues()(j);
    } else {
        T scale=mat.cwiseAbs().maxCoeff();
        if(scale==T(0))scale=T(1);
        Eigen::ColPivHouseholderQR<M> f(mat/scale);
        Eigen::Map<M>(q.data(),m,k)=f.householderQ()*M::Identity(m,k);
        for(int i=0;i<k;i++)for(int j=i;j<n;j++)r[i+j*k]=f.matrixQR()(i,j)*scale;
        for(int j=0;j<n;j++)p[j]=f.colsPermutation().indices()(j);
    }
#endif
    std::cout<<info<<'\n'<<std::setprecision(std::numeric_limits<T>::max_digits10);
    auto emit=[](const std::vector<T>&v,int rows,int cols){for(int i=0;i<rows;i++)for(int j=0;j<cols;j++)std::cout<<v[i+j*rows]<<' ';std::cout<<'\n';};
    if(info)return 0;
    if(op=="svd"){emit(u,m,k);emit(s,k,1);emit(vt,k,n);}
    else{emit(q,m,k);emit(r,k,n);for(auto v:p)std::cout<<v<<' ';std::cout<<'\n';}
    return 0;
}
int main(int argc,char**argv){int bits,m,n;std::cin>>bits>>m>>n;if(argc!=2||m<1||n<1||m>1024||n>1024)return 2;return bits==32?run<float>(m,n,argv[1]):run<double>(m,n,argv[1]);}
