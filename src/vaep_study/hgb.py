"""Numerical binary HGB training and target-domain continuation for sklearn 1.9.0."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
from sklearn.ensemble._hist_gradient_boosting.gradient_boosting import _update_raw_predictions
from sklearn.ensemble._hist_gradient_boosting.grower import TreeGrower
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from threadpoolctl import threadpool_limits

SUPPORTED_SKLEARN = "1.9.0"
BLOCK_ROWS = 8192


@dataclass
class FitResult:
    model: HistGradientBoostingClassifier
    diagnostics: dict
    training_indices: np.ndarray
    validation_indices: np.ndarray


def implementation_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def tree_prefix_hash(model, count=None):
    hasher = hashlib.sha256(model._baseline_prediction.tobytes())
    for iteration in model._predictors[:count]:
        for tree in iteration:
            hasher.update(tree.nodes.tobytes())
            hasher.update(tree.binned_left_cat_bitsets.tobytes())
            hasher.update(tree.raw_left_cat_bitsets.tobytes())
    return hasher.hexdigest()


def rows_dense(matrix, indices):
    result = np.empty((len(indices), matrix.shape[1]), dtype=np.float64, order="F")
    local_mapping = np.load(matrix.filename, mmap_mode="r") if isinstance(matrix, np.memmap) else None
    readable = local_mapping if local_mapping is not None else matrix
    try:
        for start in range(0, len(indices), BLOCK_ROWS):
            result[start:start + BLOCK_ROWS] = readable[indices[start:start + BLOCK_ROWS]]
    finally:
        if local_mapping is not None:
            local_mapping._mmap.close()
    if not np.isfinite(result).all():
        raise ValueError("This study implementation requires finite numerical features")
    return result


def predict_rows(model, matrix, indices, raw=False, threads=6):
    result = np.empty(len(indices), dtype=np.float64)
    with threadpool_limits(limits=threads, user_api="openmp"):
        for start in range(0, len(indices), BLOCK_ROWS):
            block = rows_dense(matrix, indices[start:start + BLOCK_ROWS])
            predicted = model._raw_predict(block)[:, 0] if raw else model.predict_proba(block)[:, 1]
            result[start:start + len(block)] = predicted
    return result


def _check_settings(model):
    if sklearn.__version__ != SUPPORTED_SKLEARN:
        raise RuntimeError(f"Revalidate private HGB APIs before using sklearn {sklearn.__version__}")
    if type(model) is not HistGradientBoostingClassifier:
        raise ValueError("Only HistGradientBoostingClassifier is supported")
    model._validate_params()
    categorical = model.categorical_features
    if categorical is not None and not (isinstance(categorical, str) and categorical == "from_dtype"):
        raise ValueError("Categorical features are not supported")
    if model.loss != "log_loss" or model.class_weight is not None:
        raise ValueError("Only unweighted binary log loss is supported")
    if model.scoring != "loss" or model.monotonic_cst is not None or model.interaction_cst is not None:
        raise ValueError("Only loss-based stopping without feature constraints is supported")
    if model.max_features != 1.0 or model.warm_start:
        raise ValueError("Feature subsampling and public warm_start are not supported")
    if model.validation_fraction is None:
        raise ValueError("A validation fraction is required by this study")
    if not isinstance(model.random_state, int):
        raise ValueError("An integer random_state is required")
    if hasattr(model, "classes_"):
        if not np.array_equal(model.classes_, [0, 1]) or model.n_trees_per_iteration_ != 1:
            raise ValueError("Only binary classes [0, 1] are supported")
        if model.is_categorical_ is not None or model._preprocessor is not None:
            raise ValueError("The fitted source must contain numerical features only")
        if getattr(model, "_fitted_with_sw", False) or getattr(model, "_in_fit", False):
            raise ValueError("Weighted or currently fitting source models are not supported")


def training_split(model, labels, indices):
    stopping = len(indices) > 10000 if model.early_stopping == "auto" else model.early_stopping
    if stopping:
        train, validation = train_test_split(indices, test_size=model.validation_fraction,
                                             stratify=labels[indices], random_state=model._random_seed)
        return train, validation, True
    return indices.copy(), np.empty(0, dtype=np.int64), False


def fit_bin_mapper(matrix, training_indices, model, threads):
    mapper = _BinMapper(n_bins=model.max_bins + 1, random_state=model._random_seed, n_threads=threads)
    sampled = training_indices
    if len(sampled) > mapper.subsample:
        positions = check_random_state(model._random_seed).choice(len(sampled), mapper.subsample, replace=True)
        sampled = training_indices[positions]
    mapper.fit(rows_dense(matrix, sampled))
    return mapper


def _bin_rows(matrix, indices, mapper, order):
    binned = np.empty((len(indices), matrix.shape[1]), dtype=np.uint8, order=order)
    for start in range(0, len(indices), BLOCK_ROWS):
        block = rows_dense(matrix, indices[start:start + BLOCK_ROWS])
        binned[start:start + len(block)] = mapper.transform(block)
    return binned


def _initialize(parameters, matrix, labels, indices):
    model = HistGradientBoostingClassifier(**parameters)
    _check_settings(model)
    model._preprocess_X(rows_dense(matrix, indices[:2]), reset=True)
    model._encode_y(labels[indices])
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Both classes [0, 1] are required")
    generator = check_random_state(model.random_state)
    model._random_seed = generator.randint(np.iinfo(np.uint32).max, dtype="u8")
    model._feature_subsample_rng = np.random.default_rng(generator.randint(np.iinfo(np.uint32).max, dtype="u8"))
    model._n_features = matrix.shape[1]
    model._loss = model._get_loss(sample_weight=None)
    model._predictors = []
    model._scorer = None
    return model


def fit_hgb(matrix, labels, indices, *, source=None, parameters=None, additional_iterations=None,
            threads=6, check_every_iteration=False, progress=None, splitter=None):
    """Append target-grown trees, or fit from scratch, without dense full-data copies.

    Source trees are evaluated on raw features. Only new trees use the newly fitted
    training-only bin mapper. Never pass the combined model to public warm_start.
    """
    started = time.perf_counter()
    labels = np.asarray(labels)
    indices = np.asarray(indices, dtype=np.int64)
    if matrix.ndim != 2 or len(labels) != len(matrix) or indices.ndim != 1 or len(indices) < 2:
        raise ValueError("Inconsistent feature, label or row-index shapes")
    if indices.min() < 0 or indices.max() >= len(matrix) or len(np.unique(indices)) != len(indices):
        raise ValueError("Row indices must be unique and in range")
    if not np.array_equal(np.unique(labels[indices]), [0, 1]):
        raise ValueError("Both binary labels [0, 1] are required")
    if (source is None) == (parameters is None):
        raise ValueError("Provide exactly one of source or fresh-fit parameters")
    source_hash = source_prefix = None
    if source is not None:
        _check_settings(source)
        if matrix.shape[1] != source.n_features_in_:
            raise ValueError("Source and target feature counts differ")
        source_hash = joblib.hash(source)
        source_prefix = tree_prefix_hash(source)
        model = copy.deepcopy(source)
    else:
        model = _initialize(parameters, matrix, labels, indices)
    source_iterations = len(model._predictors)
    inherited_parameters = model.get_params()
    limit = model.max_iter if additional_iterations is None else additional_iterations
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("Additional iteration budget must be a nonnegative integer")
    train_indices, validation_indices, stopping = (training_split if splitter is None else splitter)(model, labels, indices)
    if splitter is not None:
        combined = np.concatenate([train_indices, validation_indices])
        if (train_indices.ndim != 1 or validation_indices.ndim != 1 or not len(train_indices)
                or not np.array_equal(np.sort(combined), np.sort(indices))
                or bool(len(validation_indices)) != bool(stopping)):
            raise ValueError("Custom split must partition the supplied rows exactly once")
    model.do_early_stopping_ = stopping
    model._use_validation_data = stopping
    model._in_fit = False
    train_labels = labels[train_indices].astype(np.float64)
    validation_labels = labels[validation_indices].astype(np.float64)
    model.train_score_ = []
    model.validation_score_ = []
    with threadpool_limits(limits=threads, user_api="openmp"):
        model._bin_mapper = fit_bin_mapper(matrix, train_indices, model, threads)
        binned_train = _bin_rows(matrix, train_indices, model._bin_mapper, "F")
        binned_validation = _bin_rows(matrix, validation_indices, model._bin_mapper, "C")
        if source is None:
            model._baseline_prediction = model._loss.fit_intercept_only(train_labels, sample_weight=None).reshape((1, -1))
            raw_train = np.full((len(train_indices), 1), model._baseline_prediction.item())
            raw_validation = np.full((len(validation_indices), 1), model._baseline_prediction.item())
        else:
            raw_train = predict_rows(source, matrix, train_indices, raw=True, threads=threads).reshape(-1, 1)
            raw_validation = predict_rows(source, matrix, validation_indices, raw=True, threads=threads).reshape(-1, 1)
        initial_train_loss = float(model._loss(train_labels, raw_train, n_threads=threads))
        initial_validation_loss = float(model._loss(validation_labels, raw_validation, n_threads=threads)) if stopping else None
        gradient, hessian = model._loss.init_gradient_and_hessian(n_samples=len(train_indices), dtype=np.float32, order="F")
        probe_positions = np.linspace(0, len(train_indices) - 1, min(1024, len(train_indices)), dtype=int)
        probe_features = rows_dense(matrix, train_indices[probe_positions])
        validation_probe_positions = np.linspace(0, len(validation_indices) - 1, min(1024, len(validation_indices)), dtype=int)
        validation_probe_features = rows_dense(matrix, validation_indices[validation_probe_positions])
        max_raw_error = 0.
        def check_predictions():
            nonlocal max_raw_error
            public_raw = model._raw_predict(probe_features)[:, 0]
            expected = raw_train[probe_positions, 0]
            max_raw_error = max(max_raw_error, float(np.max(np.abs(public_raw - expected))))
            np.testing.assert_allclose(public_raw, expected, rtol=1e-12, atol=1e-12)
            if len(validation_probe_features):
                public_raw = model._raw_predict(validation_probe_features)[:, 0]
                expected = raw_validation[validation_probe_positions, 0]
                max_raw_error = max(max_raw_error, float(np.max(np.abs(public_raw - expected))))
                np.testing.assert_allclose(public_raw, expected, rtol=1e-12, atol=1e-12)
        check_predictions()
        if stopping:
            model._check_early_stopping_loss(raw_train, train_labels, None, raw_validation, validation_labels, None, threads)
        stopped = False
        for iteration in range(limit):
            model._loss.gradient_hessian(y_true=train_labels, raw_prediction=raw_train, sample_weight=None,
                                         gradient_out=gradient, hessian_out=hessian, n_threads=threads)
            grower = TreeGrower(X_binned=binned_train, gradients=gradient.reshape(-1), hessians=hessian.reshape(-1),
                               n_bins=model.max_bins + 1, n_bins_non_missing=model._bin_mapper.n_bins_non_missing_,
                               has_missing_values=np.zeros(matrix.shape[1], dtype=np.uint8), is_categorical=None,
                               monotonic_cst=None, interaction_cst=None, max_leaf_nodes=model.max_leaf_nodes,
                               max_depth=model.max_depth, min_samples_leaf=model.min_samples_leaf,
                               l2_regularization=model.l2_regularization, feature_fraction_per_split=model.max_features,
                               rng=model._feature_subsample_rng, shrinkage=model.learning_rate, n_threads=threads)
            grower.grow()
            tree = grower.make_predictor(binning_thresholds=model._bin_mapper.bin_thresholds_)
            model._predictors.append([tree])
            _update_raw_predictions(raw_train[:, 0], grower, threads)
            if stopping:
                raw_validation[:, 0] += tree.predict_binned(binned_validation, model._bin_mapper.missing_values_bin_idx_, threads)
                stopped = model._check_early_stopping_loss(raw_train, train_labels, None, raw_validation, validation_labels, None, threads)
            if check_every_iteration:
                check_predictions()
            if progress is not None and (iteration == 0 or (iteration + 1) % 50 == 0 or stopped or iteration + 1 == limit):
                progress({"added_iterations": iteration + 1, "limit": limit,
                          "validation_loss": -float(model.validation_score_[-1]) if stopping else None})
            if stopped:
                break
        check_predictions()
        final_validation = predict_rows(model, matrix, validation_indices, threads=threads)
    model.train_score_ = np.asarray(model.train_score_)
    model.validation_score_ = np.asarray(model.validation_score_)
    model.max_iter = source_iterations + limit if source_iterations + limit else 1
    prefix_unchanged = source is None or tree_prefix_hash(model, source_iterations) == source_prefix
    source_unchanged = source is None or joblib.hash(source) == source_hash
    if not prefix_unchanged or not source_unchanged:
        raise AssertionError("Source model or its tree prefix changed")
    if stopping:
        from sklearn.metrics import log_loss
        reconstructed = float(log_loss(validation_labels, final_validation, labels=[0, 1]))
        np.testing.assert_allclose(reconstructed, -model.validation_score_[-1], rtol=1e-8, atol=1e-11)
    else:
        reconstructed = None
    trees = [tree for iteration in model._predictors for tree in iteration]
    diagnostics = {"sklearn_version": sklearn.__version__, "implementation_sha256": implementation_hash(),
                   "mode": "continuation" if source is not None else "fresh", "source_iterations": source_iterations,
                   "max_additional_iterations": limit, "additional_iterations": model.n_iter_ - source_iterations,
                   "total_iterations": model.n_iter_, "hit_limit": model.n_iter_ - source_iterations == limit,
                   "stop_reason": "target_validation_early_stopping" if stopped else "iteration_limit",
                   "parameters_inherited": inherited_parameters, "training_rows": len(train_indices),
                   "validation_rows": len(validation_indices), "validation_positive_labels": int(validation_labels.sum()),
                   "source_unchanged": source_unchanged, "source_tree_prefix_unchanged": prefix_unchanged,
                   "source_object_hash": source_hash, "source_tree_prefix_sha256": source_prefix,
                   "initial_train_loss": initial_train_loss, "initial_validation_loss": initial_validation_loss,
                   "train_log_loss": (-model.train_score_).tolist(), "validation_log_loss": (-model.validation_score_).tolist(),
                   "validation_log_loss_reconstructed": reconstructed, "maximum_probe_raw_error": max_raw_error,
                   "every_iteration_checked": check_every_iteration, "binning": "target training rows only; sklearn 1.9.0 default subsampling",
                   "binned_bytes": binned_train.nbytes + binned_validation.nbytes,
                   "nodes": int(sum(len(tree.nodes) for tree in trees)), "leaves": int(sum(tree.nodes["is_leaf"].sum() for tree in trees)),
                   "seconds": time.perf_counter() - started}
    if source is not None:
        model.continuation_metadata_ = diagnostics
    return FitResult(model, diagnostics, train_indices, validation_indices)
