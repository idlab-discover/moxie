"""Driver: f32|f64 X.txt k method max_iter batch_size evaluate_every seed doc_prior(-1 None) word_prior(-1 None)
learning_decay learning_offset max_doc_update_iter mean_change_tol perp_tol total_samples mode(fit|partial|fit_transform) [named]."""
from std.sys import argv
from moxie.compose import ColumnTable
from moxie.decomposition import LatentDirichletAllocation
from moxie.decomposition_serialization import LatentDirichletAllocationSchema
from moxie.serialization import dumps, loads
from decomposition_testing import emit, emit_scalar, read_matrix


def evaluate[dtype: DType]() raises:
    comptime Schema = LatentDirichletAllocationSchema[dtype]
    var args = argv()
    var x = read_matrix[dtype](String(args[2]))
    var doc_prior: Optional[Float64] = None
    if Float64(String(args[9])) >= 0: doc_prior = Float64(String(args[9]))
    var word_prior: Optional[Float64] = None
    if Float64(String(args[10])) >= 0: word_prior = Float64(String(args[10]))
    var model = LatentDirichletAllocation[dtype](Int(args[3]), learning_method=String(args[4]), max_iter=Int(args[5]),
        batch_size=Int(args[6]), evaluate_every=Int(args[7]), random_state=Int(args[8]), doc_topic_prior=doc_prior,
        topic_word_prior=word_prior, learning_decay=Float64(String(args[11])), learning_offset=Float64(String(args[12])),
        max_doc_update_iter=Int(args[13]), mean_change_tol=Float64(String(args[14])), perp_tol=Float64(String(args[15])),
        total_samples=Float64(String(args[16])))
    var mode = String(args[17])
    var named = len(args) == 19 and args[18] == "named"
    if named:
        var names = List[String](capacity=x.shape[1])
        for i in range(x.shape[1]):
            names.append("term" + String(i))
        var table = ColumnTable(x, names)
        if mode == "partial":
            _ = model.partial_fit(table)
            model = Schema.decode(loads(dumps(Schema.encode(model))))
            _ = model.partial_fit(table)
        elif mode == "fit_transform":
            emit("fit_transform", model.fit_transform(table, normalize=False))
        else:
            _ = model.fit(table)
        model = Schema.decode(loads(dumps(Schema.encode(model))))
        ref fitted_names = model.feature_names_in_.value()
        for i in range(len(fitted_names)):
            print("input_name_" + String(i), fitted_names[i])
        var output_names = model.get_feature_names_out(names^)
        for i in range(len(output_names)):
            print("output_name_" + String(i), output_names[i])
        emit("transform", model.transform(table))
        emit("unnormalized", model.transform(table, normalize=False))
        emit_scalar("score", model.score(table))
        emit_scalar("perplexity", model.perplexity(table))
        emit_scalar("perplexity_sub", model.perplexity(table, sub_sampling=True))
    else:
        if mode == "partial":
            _ = model.partial_fit(x)
            model = Schema.decode(loads(dumps(Schema.encode(model))))
            _ = model.partial_fit(x)
        else:
            _ = model.fit(x)
        model = Schema.decode(loads(dumps(Schema.encode(model))))
        emit("transform", model.transform(x))
        emit("unnormalized", model.transform(x, normalize=False))
        emit_scalar("score", model.score(x))
        emit_scalar("perplexity", model.perplexity(x))
        emit_scalar("perplexity_sub", model.perplexity(x, sub_sampling=True))
    if mode != "partial":
        emit_scalar("bound", model.bound_)
        emit_scalar("n_iter", Float64(model.n_iter_))
    emit("components", model.components_.value())
    emit("exp_dirichlet", model.exp_dirichlet_component_.value())
    emit_scalar("n_batch_iter", Float64(model.n_batch_iter_))


def main() raises:
    if argv()[1] == "f32": evaluate[DType.float32]()
    else: evaluate[DType.float64]()
