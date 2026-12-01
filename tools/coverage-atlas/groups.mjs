export const groups = [
  {
    name: "Prediction",
    color: "#af9afa",
    ids: "linear_model svm tree ensemble neural_network gaussian_process kernel_ridge isotonic",
  },
  {
    name: "Representation",
    color: "#6ddab4",
    ids: "decomposition cross_decomposition manifold random_projection kernel_approximation",
  },
  {
    name: "Structure",
    color: "#76b8fc",
    ids: "cluster mixture covariance neighbors",
  },
  {
    name: "Classification",
    color: "#f19caf",
    ids: "calibration discriminant_analysis multiclass multioutput naive_bayes semi_supervised",
  },
  {
    name: "Data preparation",
    color: "#eeb56a",
    ids: "preprocessing impute feature_selection feature_extraction",
  },
  {
    name: "Composition",
    color: "#81ced6",
    ids: "compose pipeline frozen dummy model_selection cross_family shared_surface",
  },
].map((group) => ({ ...group, ids: group.ids.split(" ") }));
export const title = (id) =>
  ({
    svm: "SVM",
    naive_bayes: "Naive Bayes",
    cross_family: "Cross-family",
    semi_supervised: "Semi-supervised",
  })[id] ?? id[0].toUpperCase() + id.slice(1).replaceAll("_", " ");
