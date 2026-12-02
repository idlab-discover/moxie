// Reference-only driver. Both implementations read identical persisted inputs.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef SCIPY_REFERENCE
extern "C" {
#include "lbfgsb.h"
}
#else
#include <LBFGS.h>
#include <LBFGSB.h>
#endif

static double objective(int kind, const double* x, double* g) {
    if (kind == 0) {
        g[0] = x[0] - 1; g[1] = 2 * (x[1] - 2);
        return 0.5 * (x[0]-1)*(x[0]-1) + (x[1]-2)*(x[1]-2);
    }
    if (kind == 2) {
        g[0]=x[0];g[1]=10000*x[1];
        return 0.5*(x[0]*x[0]+10000*x[1]*x[1]);
    }
    if (kind == 3) {
        double a=x[0]-1,b=x[1]+2;
        g[0]=4*a+b;g[1]=a+3*b;
        return 0.5*(4*a*a+2*a*b+3*b*b);
    }
    const double r = x[1] - x[0]*x[0];
    g[0] = -400*x[0]*r + 2*(x[0]-1); g[1] = 200*r;
    return 100*r*r + (1-x[0])*(1-x[0]);
}
static void trace(const char* event, int count, int iteration, const double* x,
                  double f, const double* g, int status) {
    std::cout << event << ',' << count << ',' << iteration << ',' << x[0] << ','
              << x[1] << ',' << f << ',' << g[0] << ',' << g[1] << ',' << status << '\n';
}
#ifndef SCIPY_REFERENCE
struct Function {
    int kind, count = 0;
    void accepted(const Eigen::VectorXd& x, double f, const Eigen::VectorXd& g, int iteration) {
        trace("accepted", count, iteration, x.data(), f, g.data(), -1);
    }
    double operator()(const Eigen::VectorXd& x, Eigen::VectorXd& g) {
        double f = objective(kind, x.data(), g.data());
        trace("evaluation", ++count, -1, x.data(), f, g.data(), 0);
        return f;
    }
};
#endif
int main(int argc, char** argv) {
    if (argc != 10) return 2;
    const std::string method = argv[1];
    const int kind = std::stoi(argv[2]);
    const bool bounded = std::stoi(argv[3]);
    double initial[2], lower[2], upper[2];
    for(int i=0;i<2;++i) {
        initial[i]=std::stod(argv[4+i]); lower[i]=std::stod(argv[6+i]);
        upper[i]=std::stod(argv[8+i]);
    }
    std::cout << std::setprecision(17);
    std::cout << "event,evaluations,iterations,x0,x1,f,g0,g1,status\n";
#ifdef SCIPY_REFERENCE
    if (method != "lbfgsb") return 2;
    constexpr int n=2,m=10;
    double x[2]={initial[0],initial[1]},g[2]={},f=0;
    int nbd[2]={bounded?2:0,bounded?2:0};
    std::vector<double> wa(2*m*n+5*n+11*m*m+8*m,0);
    int iwa[3*n]={},task[2]={},lsave[4]={},isave[44]={},ln_task[2]={};
    double dsave[29]={};
    int count=0,iterations=0;
    for(int safety=0;safety<50000;++safety) {
        setulb(n,m,x,lower,upper,nbd,&f,g,0.0,1e-8,wa.data(),iwa,task,
               lsave,isave,dsave,50,ln_task);
        if(task[0]==3) {
            f=objective(kind,x,g);
            trace("evaluation",++count,iterations,x,f,g,task[1]);
        } else if(task[0]==1) {
            trace("accepted",count,++iterations,x,f,g,task[1]);
            if(iterations>=1000 || count>=15000) {task[0]=5;task[1]=504;}
        } else {
            trace("final",count,iterations,x,f,g,task[1]);
            return task[0]==4?0:1;
        }
    }
    return 1;
#else
    Function fun{kind};
    Eigen::VectorXd x(2),lo(2),hi(2);
    for(int i=0;i<2;++i) {x[i]=initial[i];lo[i]=lower[i];hi[i]=upper[i];}
    double f=0; int iterations=0;
    try {
        if(method=="lbfgsb") {
            if(!bounded) {lo.setConstant(-INFINITY);hi.setConstant(INFINITY);}
            LBFGSpp::LBFGSBParam<double> params;
            params.m=10;params.epsilon=1e-8;params.epsilon_rel=0;
            params.past=0;params.max_iterations=1000;params.max_linesearch=50;
            LBFGSpp::LBFGSBSolver<double> solver(params);
            iterations=solver.minimize(fun,x,f,lo,hi);
        } else if(method=="lbfgs" && !bounded) {
            LBFGSpp::LBFGSParam<double> params;
            params.m=10;params.epsilon=1e-8;params.epsilon_rel=0;
            params.past=0;params.max_iterations=1000;params.max_linesearch=50;
            LBFGSpp::LBFGSSolver<double> solver(params);
            iterations=solver.minimize(fun,x,f);
        } else return 2;
    } catch(const std::exception& err) {std::cerr<<err.what()<<'\n';return 1;}
    double g[2];objective(kind,x.data(),g);
    // LBFGS++ returns an iteration count, not a termination-reason enum.
    trace("final",fun.count,iterations,x.data(),f,g,-1);
    return 0;
#endif
}
