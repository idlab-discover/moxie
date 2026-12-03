"""MeanShift differential coverage against scikit-learn; no Python participates in the native runtime."""
from collections import defaultdict
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.cluster import MeanShift, estimate_bandwidth, get_bin_seeds

FAMILY = Path(__file__).resolve().parents[1]

def run(dtype, mode, x, options, seeds=None):
    args=[FAMILY/'builds/mean_shift_driver',32 if dtype==np.float32 else 64,mode,*x.shape,*options]
    args.extend(map(float,x.ravel()))
    if seeds is not None: args.extend(map(float,seeds.ravel()))
    p=subprocess.run(list(map(str,args)),text=True,capture_output=True)
    assert p.returncode==0,(args[:10],p.stderr)
    result=defaultdict(list)
    for line in p.stdout.splitlines():
        key,*values=line.split(); result[key].extend(values)
    return {key:np.array(values,dtype=float if key in ['CENTER','BANDWIDTH'] else int) for key,values in result.items()}

def main():
    rng=np.random.RandomState(72); reports=[]
    boundary_cases = {
        np.float32: [-.25, -1.125, -3.375, 3.875, -3.75, -.75, 4],
        np.float64: [1.4, -1.5, -.5, 0, -1.2, 1.3, .7],
    }
    for dtype in [np.float32,np.float64]:
        tol=3e-5 if dtype==np.float32 else 1e-12
        # Scaling precision changes first-neighborhood membership at the radius.
        boundary = np.array(boundary_cases[dtype], dtype=dtype).reshape(-1, 1)
        estimated = float(estimate_bandwidth(boundary))
        auto = MeanShift(bin_seeding=True, max_iter=0).fit(boundary)
        explicit = MeanShift(bandwidth=estimated, bin_seeding=True, max_iter=0).fit(boundary)
        assert auto.cluster_centers_.shape != explicit.cluster_centers_.shape
        for bandwidth, expected in [(-1, auto), (estimated, explicit)]:
            out = run(dtype, 'fit', boundary, [bandwidth, 1, 1, 0, -1])
            np.testing.assert_array_equal(out['SHAPE'], expected.cluster_centers_.shape)
            np.testing.assert_allclose(out['CENTER'], expected.cluster_centers_.ravel(), rtol=tol, atol=tol)
            np.testing.assert_array_equal(out['LABEL'], expected.labels_)
            np.testing.assert_array_equal(out['PREDICT'], expected.predict(boundary))
            assert out['ITER'][0] == expected.n_iter_
            reports.append(f'{dtype.__name__}/seed-radius-boundary/{bandwidth}')

        x=np.vstack([rng.normal(loc=v,scale=.25,size=(21,3)) for v in [-3,0,3]]).astype(dtype)
        cases=[('blobs',x),('toy',np.array([[1,1],[2,1],[1,0],[4,7],[3,5],[3,6]],dtype=dtype)),
               ('constant',np.ones((10,1),dtype=dtype)),('duplicates',np.array([[1],[1],[1],[2],[2],[2],[3],[3]],dtype=dtype)),
               ('ties',np.array([[-2],[0],[2]],dtype=dtype)),('singleton',np.array([[7,3]],dtype=dtype)),
               ('wide',rng.normal(size=(23,17)).astype(dtype))]
        for name,data in cases:
            for bandwidth in [None,.5,2.]:
                for max_iter in [0,1,300]:
                    for cluster_all in [False,True]:
                        for binning in [False,True]:
                            config=dict(bandwidth=bandwidth,max_iter=max_iter,cluster_all=cluster_all,bin_seeding=binning)
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore'); expected=MeanShift(**config).fit(data)
                            mode='fit' if cluster_all else 'orphans'
                            out=run(dtype,mode,data,[-1 if bandwidth is None else bandwidth,int(binning),1,max_iter,-1])
                            context=f'{dtype.__name__}/{name}/{config}'
                            np.testing.assert_array_equal(out['SHAPE'],expected.cluster_centers_.shape,err_msg=context)
                            np.testing.assert_allclose(out['CENTER'].reshape(expected.cluster_centers_.shape),expected.cluster_centers_,rtol=tol,atol=tol,err_msg=context)
                            np.testing.assert_array_equal(out['LABEL'],expected.labels_,err_msg=context)
                            np.testing.assert_array_equal(out['PREDICT'],expected.predict(data),err_msg=context)
                            assert out['ITER'][0]==expected.n_iter_,context
                            reports.append(context)
        for seed_data in [x[:3],np.array([[99,99,99],[-3,-3,-3]],dtype=dtype),np.vstack([x[0],x[0]])]:
            expected=MeanShift(bandwidth=1,seeds=seed_data,cluster_all=False).fit(x)
            out=run(dtype,'orphans',x,[1,1,99,300,len(seed_data)],seed_data)
            np.testing.assert_allclose(out['CENTER'].reshape(expected.cluster_centers_.shape),expected.cluster_centers_,rtol=tol,atol=tol)
            np.testing.assert_array_equal(out['LABEL'],expected.labels_)
            assert out['ITER'][0]==expected.n_iter_
            reports.append(f'{dtype.__name__}/explicit-seeds/{len(seed_data)}')
        for quantile in [0,.3,.5,1]:
            for samples in [None,1,7,100]:
                expected=estimate_bandwidth(x,quantile=quantile,n_samples=samples,random_state=17)
                out=run(dtype,'bandwidth',x,[quantile,samples or 0,17,0,0])
                np.testing.assert_allclose(out['BANDWIDTH'][0],expected,rtol=tol,atol=tol)
                reports.append(f'{dtype.__name__}/bandwidth/{quantile}/{samples}')
        large=rng.normal(size=(503,2)).astype(dtype)
        expected=estimate_bandwidth(large,quantile=.03)
        out=run(dtype,'bandwidth',large,[.03,0,0,0,0])
        np.testing.assert_allclose(out['BANDWIDTH'][0],expected,rtol=tol,atol=tol)
        reports.append(f'{dtype.__name__}/bandwidth/batch-boundary')
        bins=np.array([[-2.5],[-1.5],[-.5],[.5],[1.5],[2.5],[.6],[.6]],dtype=dtype)
        for size in [0,.01,.3,1]:
            for freq in [1,2,99]:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore'); expected=get_bin_seeds(bins,size,freq)
                out=run(dtype,'bins',bins,[size,freq,0,0,0])
                np.testing.assert_array_equal(out['SHAPE'], [len(expected), bins.shape[1]])
                np.testing.assert_allclose(out.get('CENTER',np.array([])),expected.ravel(),rtol=tol,atol=tol)
                reports.append(f'{dtype.__name__}/bins/{size}/{freq}')
    result=dict(sklearn=sklearn.__version__,cases=reports,numpy=np.__version__,python=sys.version,platform=platform.platform(),flags=['-O3','--fp-mode=contract=off'],seed=72,threads=1,tolerances='exact labels, shape and n_iter; centers/bandwidth Float32 3e-5, Float64 1e-12 (shared widened reduction)',oracle='scikit-learn MeanShift, estimate_bandwidth and get_bin_seeds with their NearestNeighbors queries',assembly_receipt=json.loads((FAMILY/'builds/deps/ASSEMBLY.json').read_text()))
    (FAMILY/'builds/mean_shift-parity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'PASS: {len(reports)} MeanShift differential configurations')

if __name__=='__main__': main()
