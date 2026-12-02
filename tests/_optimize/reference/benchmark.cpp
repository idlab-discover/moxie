#include <LBFGS.h>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

struct Diagonal {
    int calls=0;
    double operator()(const Eigen::VectorXd& x, Eigen::VectorXd& g) {
        ++calls;
        double result=0;
        for(int i=0;i<x.size();++i) {
            double weight=i%8+1;
            g[i]=weight*x[i];
            result+=0.5*weight*x[i]*x[i];
        }
        return result;
    }
    void accepted(const Eigen::VectorXd&, double, const Eigen::VectorXd&, int) {}
};
int main(int argc, char** argv) {
    if(argc!=4) return 2;
    std::string mode=argv[1];int n=std::stoi(argv[2]),reps=std::stoi(argv[3]);
    if(n<=0 || reps<=0) return 2;
    Eigen::VectorXd x(n),g(n),direction(n),work(n);
    for(int i=0;i<n;++i) {x[i]=(i%7+1)/8.0;g[i]=(i%8+1)*x[i];}
    LBFGSpp::LBFGSParam<double> params;
    params.m=10;params.epsilon=1e-6;params.epsilon_rel=0;params.past=0;params.max_iterations=1000;
    LBFGSpp::LBFGSSolver<double> solver(params);
    LBFGSpp::BFGSMat<double> history;history.reset(n,10);
    for(int i=0;i<10;++i) history.add_correction(x,g);
    Diagonal objective;
    double checksum=0;int iterations=0;
    auto start=std::chrono::steady_clock::now();
    for(int rep=0;rep<reps;++rep) {
        x[0]=(rep%7+1)/8.0;
        if(mode=="allocate") {
            LBFGSpp::LBFGSSolver<double> fresh(params);
            fresh.benchmark_reset(n);
            checksum+=fresh.benchmark_size();
        } else if(mode=="objective") {
            checksum+=objective(x,g);
        } else if(mode=="update") {
            g[0]=x[0];history.add_correction(x,g);
            checksum+=history.theta();
        } else if(mode=="direction") {
            g[0]=x[0];history.apply_Hv(g,-1,direction);checksum+=direction[0];
        } else if(mode=="solve") {
            work=x;double f;
            iterations+=solver.minimize(objective,work,f);
            double maxgrad=solver.final_grad().cwiseAbs().maxCoeff();
            if(maxgrad>1e-6) return 1;
            checksum+=f;
        } else return 2;
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<std::setprecision(17)<<elapsed<<' '<<checksum<<' '<<objective.calls<<' '<<iterations<<'\n';
}
