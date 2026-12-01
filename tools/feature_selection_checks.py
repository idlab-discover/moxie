"""Feature-selection build, native tests and sklearn parity via the shared assembler."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
from feature_selection_assembly import assemble as assemble_live
from compiler_limits import compiler_command
TESTS=ROOT/'tests/feature_selection'
EXAMPLES=ROOT/'examples/feature_selection'
UNIVARIATE=TESTS/'univariate'
def run(*args, cwd=ROOT, check=True, capture=False):
    env=os.environ.copy()
    for key,folder in [('XDG_CACHE_HOME','cache'),('PIXI_CACHE_DIR','pixi-cache'),('MODULAR_CACHE_DIR','modular-cache'),('TMPDIR','tmp')]:
        path=cwd/'.pixi'/folder; path.mkdir(parents=True,exist_ok=True); env[key]=str(path)
    env['PYTHONDONTWRITEBYTECODE']='1'
    return subprocess.run(compiler_command(args),cwd=cwd,env=env,check=check,capture_output=capture,text=True)
def assemble(c):
    assemble_live(c, run)
def compile_file(c,source,name):
    run('mojo','build','-O3','-I',c/'builds/deps','-I',EXAMPLES,'-I',ROOT/'examples',source,'-o',c/'builds'/name,cwd=c)
def main(action=None):
    action=action or sys.argv[1]
    assert action in ['build','test','example','parity','test-only','parity-only']
    if not action.endswith('-only'):
        assemble(ROOT)
        run('mojo','precompile','-I',ROOT/'builds/deps',ROOT/'builds/deps/moxie','-o',ROOT/'builds/package.mojoc')
        compile_file(ROOT, ROOT/'examples/estimator.mojo','example')
        compile_file(ROOT, ROOT/'examples/feature_selection.mojo','selection-example')
        compile_file(ROOT, EXAMPLES/'from_model.mojo','from-model-example')
        compile_file(ROOT, EXAMPLES/'from_model_incremental.mojo','from-model-incremental-example')
        compile_file(ROOT, EXAMPLES/'rfe.mojo','rfe-example')
        compile_file(ROOT, EXAMPLES/'rfe_path.mojo','rfe-path-example')
        compile_file(ROOT, EXAMPLES/'mutual_info.mojo','mutual-info-example')
        compile_file(ROOT, EXAMPLES/'sequential.mojo','sequential-example')
        compile_file(ROOT, EXAMPLES/'rfecv.mojo','rfecv-example')
        for name in ['contracts','capabilities','family','selection','extensions','variance','univariate','from_model','from_model_incremental','ridge_importance','bayesian_ridge_importance','linear_regression_importance','linear_svc_importance','svc_importance','logistic_importance','ridge_classifier_importance','rfe','rfe_path','mutual_info','sequential','rfecv','classifier_int','classifier_string','fluent','pipeline']:
            source = ROOT/f'tests/test_{name}.mojo' if name in ('contracts', 'capabilities') else TESTS/f'test_{name}.mojo'
            compile_file(ROOT, source, 'feature-selection-' + name)
        for source in sorted(UNIVARIATE.glob('test_*.mojo')):
            compile_file(ROOT, source, 'univariate-' + source.stem)
        compile_file(ROOT, EXAMPLES/'univariate.mojo', 'univariate-example')
        compile_file(ROOT, TESTS/'test_svc_consumer.mojo', 'svc-consumer')
    if action=='example': run(ROOT/'builds/selection-example')
    if action in ('test', 'test-only'):
        run(sys.executable, TESTS/'test_compiler_limits.py')
        for name in ['contracts','capabilities','family','selection','extensions','variance','univariate','from_model','from_model_incremental','ridge_importance','bayesian_ridge_importance','linear_regression_importance','linear_svc_importance','svc_importance','logistic_importance','ridge_classifier_importance','rfe','rfe_path','mutual_info','sequential','rfecv','classifier_int','classifier_string','fluent','pipeline']: run(ROOT/'builds'/('feature-selection-' + name))
        for source in sorted(UNIVARIATE.glob('test_*.mojo')):
            run(ROOT/'builds'/('univariate-' + source.stem))
        run(ROOT/'builds/univariate-example')
        run(ROOT/'builds/from-model-example')
        run(ROOT/'builds/from-model-incremental-example')
        run(ROOT/'builds/rfe-example')
        run(ROOT/'builds/rfe-path-example')
        run(ROOT/'builds/mutual-info-example')
        run(ROOT/'builds/sequential-example')
        run(ROOT/'builds/rfecv-example')
        run(ROOT/'builds/svc-consumer')
        for source in ['tests/feature_selection/compile_fail/missing_predict.mojo','tests/feature_selection/compile_fail/sparse.mojo','tests/feature_selection/univariate/compile_fail/mixed_score_dtype.mojo','tests/feature_selection/compile_fail/rfe_probability.mojo','tests/feature_selection/compile_fail/rfecv_probability.mojo','tests/feature_selection/compile_fail/sequential_predict.mojo']:
            result=run('mojo','build','-I',ROOT/'builds/deps',ROOT/source,'-o',ROOT/'builds/invalid',check=False,capture=True)
            expected="required function 'predict' is not implemented" if 'missing_predict' in source else ('score' if 'mixed_score_dtype' in source else ('predict_proba' if 'rfe_probability' in source or 'rfecv_probability' in source else ('predict' if 'sequential_predict' in source else 'SparseSelectionState')))
            assert result.returncode != 0 and expected in result.stderr, result.stderr
        mismatch=run('mojo','build','-I',ROOT/'builds/deps','-I',EXAMPLES,TESTS/'compile_fail/rfe_observer.mojo','-o',ROOT/'builds/invalid-observer',check=False,capture=True)
        assert mismatch.returncode != 0 and 'RFE observer estimator type must match' in mismatch.stderr, mismatch.stderr
        incremental=run('mojo','build','-I',ROOT/'builds/deps',TESTS/'compile_fail/from_model_partial_fit.mojo','-o',ROOT/'builds/invalid-incremental',check=False,capture=True)
        assert incremental.returncode != 0 and 'partial_fit' in incremental.stderr, incremental.stderr
    if action in ('parity', 'parity-only'):
        run(sys.executable, TESTS/'parity_variance.py')
        run(sys.executable, UNIVARIATE/'parity.py', '--assembly-root', ROOT)
        run(sys.executable, TESTS/'parity_from_model.py')
        run(sys.executable, TESTS/'parity_from_model_incremental.py')
        run(sys.executable, TESTS/'parity_rfe.py')
        run(sys.executable, TESTS/'parity_rfe_path.py')
        run(sys.executable, TESTS/'parity_mutual_info.py')
        run(sys.executable, TESTS/'parity_labels.py')
        run(sys.executable, TESTS/'parity_sequential.py')
        run(sys.executable, TESTS/'parity_rfecv.py')
        run(sys.executable, TESTS/'parity_classifier_selection.py')
        run(sys.executable, TESTS/'parity_linear_svc.py')
        run(sys.executable, TESTS/'parity_least_angle_importance.py')
        run(sys.executable, TESTS/'parity_multitask_importance.py')
        run(sys.executable, TESTS/'parity_svc.py')
        run(sys.executable, TESTS/'parity_svc.py', '--nu-svc')
        run(sys.executable, TESTS/'parity_svr_importance.py')
        run(sys.executable, TESTS/'parity_logistic_importance.py')
        run(sys.executable, TESTS/'parity_ridge_classifier.py')
        run(sys.executable, TESTS/'parity_linear_regression_importance.py')
        run(sys.executable, TESTS/'parity_linear_regression_importance.py', '--bayesian-ridge')
        run(sys.executable, TESTS/'parity_linear_regression_importance.py', '--linear-svr')
    print('PASS', action)
if __name__=='__main__': main()
