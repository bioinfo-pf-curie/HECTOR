# src/HECTOR/info.py
"""
Display information about a trained HECTOR model.

Command-line usage:
    modelinfo --model PATH/TO/MODEL_FILE_OR_DIR
"""
from pathlib import Path

from skops.io import get_untrusted_types, load


def load_model(model: str):
    model = Path(model)
    model_file = model / "my-model.skops" if model.is_dir() else model
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    return load(model_file, trusted=get_untrusted_types(file=model_file))


def _estimator_params(est):
    return est.get_params() if hasattr(est, "get_params") else {}


def get_info(clf) -> dict:
    """Collect the main characteristics of a trained HierarchicalClassifier."""
    n_samples = getattr(clf, "n_samples_", None)
    n_features = len(getattr(clf, "features_names_", []) or [])

    if clf.method == "level":
        labels = sorted(map(str, clf.inv_mapping_label_.values()))
        label_params = _estimator_params(clf.label_estimator_)
    else:
        labels = sorted({str(lbl) for m in clf.inv_mapping_label_.values() for lbl in m.values()})
        label_params = {
            str(fam): _estimator_params(est) for fam, est in clf.label_estimator_.items()
        }

    try:
        from importlib.metadata import version
        package_version = version("HECTOR")
    except Exception:
        package_version = None

    return {
        "package_version": package_version,
        "classifier_version": getattr(clf, "version", None),
        "python_version": getattr(clf, "python_version", None),
        "sklearn_version": getattr(clf, "_sklearn_version_", None),
        "build_date": getattr(clf, "build_date", None),
        "method": clf.method,
        "X_train_shape": (n_samples, n_features),
        "families": sorted(map(str, clf.inv_mapping_family_.values())),
        "labels": labels,
        "family_estimator": f"{clf.family_estimator_.__class__.__name__}",
        "family_params": _estimator_params(clf.family_estimator_),
        "label_estimator": clf.label_estimator_.__class__.__name__
        if clf.method == "level"
        else next(iter(clf.label_estimator_.values())).__class__.__name__,
        "label_params": label_params,
    }


def main(model: str):
    import click

    info = get_info(load_model(model))
    shape = info["X_train_shape"]
    n_samples = shape[0] if shape[0] is not None else "unknown (model trained with an older version)"

    click.echo(f"HECTOR package version : {info['package_version']}")
    click.echo(f"Classifier version     : {info['classifier_version']}")
    click.echo(f"Python version         : {info['python_version']}")
    click.echo(f"scikit-learn version   : {info['sklearn_version']}")
    click.echo(f"Build date             : {info['build_date']}")
    click.echo(f"Method                 : {info['method']}")
    click.echo(f"X_train dimensions     : {n_samples} samples x {shape[1]} features")
    click.echo(f"Families ({len(info['families'])}): {', '.join(info['families'])}")
    click.echo(f"Labels ({len(info['labels'])}): {', '.join(info['labels'])}")
    click.echo(f"Family estimator ({info['family_estimator']}) parameters:")
    for k, v in info["family_params"].items():
        click.echo(f"    {k}: {v}")
    click.echo(f"Label estimator ({info['label_estimator']}) parameters:")
    if info["method"] == "level":
        for k, v in info["label_params"].items():
            click.echo(f"    {k}: {v}")
    else:
        for fam, params in info["label_params"].items():
            click.echo(f"  [{fam}]")
            for k, v in params.items():
                click.echo(f"    {k}: {v}")
