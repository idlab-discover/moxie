"""Run original pinned CV bodies with sklearn 1.9.1 validation infrastructure."""
from pathlib import Path
import ast, hashlib, importlib.util, json, os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parents[4]
ORACLE=WORKSPACE/'scikit-learn'
REV='4358542a1bd39af2e7e1cbace8b9fed067473c5b'
if '--oracle' not in sys.argv:
    # Moxie's reference environment (sklearn 1.9.1) supplies Python-only infrastructure.
    python=Path(os.environ.get('MOXIE_REFERENCE_PYTHON',str(WORKSPACE/'moxie/.pixi/envs/default/bin/python')))
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    subprocess.run([str(python),str(Path(__file__).resolve()),'--oracle',*sys.argv[1:]],env=env,check=True)
    raise SystemExit()
sys.dont_write_bytecode=True
import numpy as np
import sklearn
import sklearn.model_selection._validation as infrastructure
import sklearn.utils._metadata_requests as metadata
assert sklearn.__version__=='1.9.1',sklearn.__version__
assert subprocess.check_output(['git','-C',str(ORACLE),'rev-parse','HEAD'],text=True).strip()==REV
files=['sklearn/model_selection/_validation.py','sklearn/utils/_metadata_requests.py','sklearn/dummy.py','sklearn/naive_bayes.py','sklearn/model_selection/_plot.py','sklearn/model_selection/_split.py']
assert not subprocess.check_output(['git','-C',str(ORACLE),'status','--porcelain','--',*files],text=True)
ns=vars(infrastructure).copy()
ns['array_device']=lambda x: None
ns['move_to']=lambda x,**kwargs: np.asarray(x)
body=next(n for n in ast.parse((ORACLE/files[1]).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_manual_routing')
meta=vars(metadata).copy();exec(compile(ast.Module(body=[body],type_ignores=[]),str(ORACLE/files[1]),'exec'),meta);ns['_manual_routing']=meta['_manual_routing']
functions=[n for n in ast.parse((ORACLE/files[0]).read_text()).body if isinstance(n,ast.FunctionDef)]
for function in functions:function.decorator_list=[]
exec(compile(ast.Module(body=functions,type_ignores=[]),str(ORACLE/files[0]),'exec'),ns)
spec=importlib.util.spec_from_file_location('sklearn._moxie_dummy_reference',ORACLE/files[2]);dummy=importlib.util.module_from_spec(spec);spec.loader.exec_module(dummy)
split_spec = importlib.util.spec_from_file_location('sklearn.model_selection._moxie_split_reference', ORACLE / files[5])
split = importlib.util.module_from_spec(split_spec)
split_spec.loader.exec_module(split)
prediction_ns = dict(ns, check_cv=split.check_cv)
if '--write-svc-permutation-fixtures' in sys.argv:
    from permutation_parity import svc_permutation_datasets, write_svc_permutation_fixtures

    directory = Path(sys.argv[sys.argv.index('--write-svc-permutation-fixtures') + 1])
    directory.mkdir(parents=True, exist_ok=True)
    write_svc_permutation_fixtures(directory, *svc_permutation_datasets(ORACLE))
    raise SystemExit()
if '--svc-permutation-reference-only' in sys.argv:
    from permutation_parity import svc_permutation_datasets, svc_permutation_reference

    datasets, y = svc_permutation_datasets(ORACLE)
    for _, score, null_scores, pvalue in svc_permutation_reference(
        prediction_ns, split.StratifiedKFold, datasets, y,
    ):
        print(score, *null_scores, pvalue, sep='\n')
    raise SystemExit()
if '--svc-permutations-only' in sys.argv:
    from permutation_parity import check_svc_permutations

    binary = Path(sys.argv[sys.argv.index('--svc-permutations-only') + 1]).resolve()
    check_svc_permutations(prediction_ns, split.StratifiedKFold, ORACLE, binary)
    raise SystemExit()
if '--permutations-only' in sys.argv:
    from permutation_parity import check_permutations

    root = Path(sys.argv[sys.argv.index('--permutations-only') + 1]).resolve()
    check_permutations(prediction_ns, split, dummy, root)
    raise SystemExit()
if '--splitter-cv-only' in sys.argv:
    from splitter_cv_parity import check_splitter_cv

    binary = Path(sys.argv[sys.argv.index('--splitter-cv-only') + 1]).resolve()
    check_splitter_cv(prediction_ns, split, dummy, binary)
    raise SystemExit()

if '--predictions-only' in sys.argv:
    from prediction_parity import check_predictions

    check_predictions(prediction_ns, dummy, split, Path(sys.argv[sys.argv.index('--predictions-only') + 1]).resolve())
    raise SystemExit()
if '--display-factories-only' in sys.argv:
    from incremental_display_parity import check_display_factories

    binary = Path(sys.argv[sys.argv.index('--display-factories-only') + 1]).resolve()
    check_display_factories(prediction_ns, split, dummy, ORACLE, binary)
    raise SystemExit()
if '--curves-only' in sys.argv:
    from curve_parity import check_curves
    from learning_parity import check_learning

    root = Path(sys.argv[sys.argv.index('--curves-only') + 1]).resolve()
    check_curves(prediction_ns, dummy, root, split)
    check_learning(prediction_ns, dummy, root, split)
    raise SystemExit()
X=np.zeros((8,2));y=np.arange(8,dtype=float)
from sklearn.model_selection import KFold
cv=list(KFold(4).split(X))
model=dummy.DummyRegressor()
expected_scores=ns['cross_val_score'](model,X,y,cv=cv)
expected_prediction=ns['cross_val_predict'](model,X,y,cv=cv)
result=ns['cross_validate'](model,X,y,cv=cv,return_train_score=True,return_estimator=True,return_indices=True)
assert len(result['estimator'])==4
actual_scores=[];actual_prediction=[]
for line in subprocess.check_output([str(ROOT/'builds/evaluation')],text=True).splitlines():
    fields=line.split()
    if fields[0]=='score':actual_scores.append(float(fields[2]))
    if fields[0]=='prediction':actual_prediction.append(float(fields[2]))
np.testing.assert_allclose(actual_scores,expected_scores,rtol=1e-13,atol=1e-13)
np.testing.assert_allclose(actual_prediction,expected_prediction,rtol=1e-13,atol=1e-13)
from curve_parity import check_curves
curve_report=check_curves(prediction_ns,dummy,ROOT,split)
from learning_parity import check_learning
learning_report=check_learning(prediction_ns,dummy,ROOT,split)
from permutation_parity import check_permutations
permutation_report=check_permutations(prediction_ns,split,dummy,ROOT)
from prediction_parity import check_predictions
prediction_report=check_predictions(prediction_ns,dummy,split,ROOT)
from incremental_display_parity import check_display_factories, check_incremental_display
check_display_factories(prediction_ns, split, dummy, ORACLE, ROOT / 'builds/displays_estimator')
extra = check_incremental_display(ns, ROOT, ORACLE)
report=dict(incremental_display=extra,class_predictions=prediction_report,permutations=permutation_report,learning=learning_report,curves=curve_report,reference=REV,support_sklearn=sklearn.__version__,files={f:hashlib.sha256((ORACLE/f).read_bytes()).hexdigest() for f in files},scores=len(actual_scores),predictions=len(actual_prediction),rtol=1e-13,atol=1e-13)
dest=ROOT/'docs/private/reference/parity.json';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(report,indent=2)+'\n')
print('PASS original CV bodies and real DummyRegressor: 4 scores, 8 predictions; tolerance 1e-13')
