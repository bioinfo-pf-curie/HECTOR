# src/HECTOR/train.py
"""
HECTOR - Training Entrypoint for Hierarchical Classifier

This module provides a `main(config_path: str)` function that:

    1. Loads training parameters from a YAML configuration file.
    2. Loads and preprocesses input data (features and labels).
    3. Initializes and trains a HierarchicalClassifier using cross-validation.
    4. For each fold, outputs a CSV file with predicted probabilities and ground truth labels.
    5. Saves label/family mappings, cross-validation scores, and the configuration used.
    6. Trains a final model on the full dataset and saves the trained model.

Usage (from CLI):
    train --config path/to/config.yaml
"""

import datetime
import importlib
import inspect
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from skops.io import dump, get_untrusted_types, load
from xgboost import XGBClassifier

from HECTOR.HierarchicalClassifier import HierarchicalClassifier

###################################
## Model creation function
###################################

def create_model(model_cfg: dict, global_random_state=None):
    """
        Create a scikit-learn model (or XGBoost, etc.) from a YAML config.

        Args:
            model_cfg (dict): Example:
            {
                "class": "xgboost.XGBClassifier",
                "params": {"n_estimators": 100, "max_depth": 3}
            }

        Returns:
            Configured model instance
    """
    if "class" not in model_cfg:
        raise ValueError("Each model must have a 'class' key (e.g., 'xgboost.XGBClassifier').")
    
    class_path = model_cfg["class"]          # e.g., "sklearn.ensemble.RandomForestClassifier"
    params = model_cfg.get("params", {}).copy()

    # Dynamic import
    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)

    # Check if the model accepts a random_state
    sig = inspect.signature(cls.__init__)
    if global_random_state is not None and "random_state" in sig.parameters and "random_state" not in params:
        params["random_state"] = global_random_state

    return cls(**params)

###################################
## Logger setup function
###################################

def setup_logger():
    """
    Setup a logger for the training process
    """
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger(__name__)

###################################
## Data loading functions 
###################################

def load_data(cfg: dict):
    """    
    Load features and labels from CSV files specified in the configuration

    Args:
        cfg (dict): Configuration dictionary containing paths and options for data loading
    Returns:
        tuple: A tuple containing:
            - df_X (pd.DataFrame): DataFrame of features
            - df_y (pd.DataFrame): DataFrame of labels with 'family' and 'label' columns
    """
    if 'data' not in cfg or 'X_path' not in cfg['data'] or 'y_path' not in cfg['data']:
        raise ValueError("Configuration must contain 'data' section with 'X_path' and 'y_path'.")
    if not Path(cfg['data']['X_path']).exists():
        raise FileNotFoundError(f"Features file not found: {cfg['data']['X_path']}")
    if not Path(cfg['data']['y_path']).exists():
        raise FileNotFoundError(f"Labels file not found: {cfg['data']['y_path']}")
    
    df_X = pd.read_csv(
        cfg['data']['X_path'],
        index_col=cfg['data'].get('index_col', 0),
        compression=cfg['data'].get('compression', None)
    )
    df_y = pd.read_csv(
        cfg['data']['y_path'],
        header=cfg['data'].get('y_header', None),
        index_col=cfg['data'].get('y_index_col', 0),
        names=["family", "label"]
    )
    if cfg['data'].get('transpose', False): # Transpose if specified
        df_X = df_X.T
    return df_X, df_y


###################################
## Sample weights functions
###################################

def class_weights_effective_number(y, beta=0.9995):
    """
    Compute class weights based on the effective number of samples, as described in:
    Cui,et al (2019). Class-balanced loss based on effective number of samples. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition.
    """
    classes, counts = np.unique(y, return_counts=True)
    weights = {}
    for c, n in zip(classes, counts):
        effective_n = (1 - beta**n) / (1 - beta)       # nombre effectif
        weights[c] = 1.0 / (effective_n + 1e-12)       # poids inverse
    # normalization (mean weights = 1)
    mean_w = np.mean(list(weights.values()))
    for k in weights:
        weights[k] /= (mean_w + 1e-12)
    return weights

def sample_weights_from_class_weights(y, class_weights):
    """
    Convert a dictionary of class weights into a sample weight array aligned with the labels in y.
    """
    return np.array([class_weights[int(t)] for t in y], dtype=np.float32)

def compute_sample_weights(y, method='effective_number', beta=0.9995):
    """
    Compute sample weights based on the specified method.

    Args:
        y (array-like): Array of integer labels. If string labels are passed, they must be converted to integers for correct weighting.
        method (str): Method to compute weights. Options: 'effective_number', 'inverse_freq', 'balanced'.
        beta (float): Hyperparameter for effective number method.

    Returns:
        np.ndarray: Array of sample weights aligned with y.
    """
    # Encode any label type (str, int, ...) as contiguous integers
    _, y_int = np.unique(np.asarray(y), return_inverse=True)

    if method == 'effective_number':
        class_weights = class_weights_effective_number(y_int, beta)
        return sample_weights_from_class_weights(y_int, class_weights)
    elif method == 'inverse_freq':
        classes, counts = np.unique(y_int, return_counts=True)
        class_weights = {int(c): 1.0 / (n + 1e-12) for c, n in zip(classes, counts)}
        mean_w = np.mean(list(class_weights.values()))
        for k in class_weights:
            class_weights[k] /= (mean_w + 1e-12)
        return sample_weights_from_class_weights(y_int, class_weights)
    elif method == 'balanced':
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_int)
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_int)
        class_weights = {int(c): w for c, w in zip(classes, weights)}
        return sample_weights_from_class_weights(y_int, class_weights)
    else:
        raise ValueError(f"Unknown weighting method: {method}")


###################################
## Main training function
###################################

def main(config_path: str):
    
    # Load configuration
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    logger = setup_logger()
    file_handler = None
    try:
        # Date for output directory
        logger.info("Setting up output directory...")
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(cfg['output']['dir']) / f"train_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {out_dir}")

        # Save logs to file : train.log
        file_handler = logging.FileHandler(out_dir / "train.log")
        file_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(file_handler)

        ################################ EN TEST ################################

        # System configuration
        system = cfg['system']

        device = system.get('device', 'cpu').lower()    # Default to 'cpu' if not specified
        n_jobs = system.get('n_jobs', -1)

        '''
        if device == 'cuda':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available on this system. Please check your PyTorch installation.")
            logger.info("Using CUDA for training.")
        elif device == 'gpu':
            import xgboost as xgb
            if not xgb.rabit.get_rank() == 0:
                raise RuntimeError("GPU is not available on this system. Please check your XGBoost installation.")
            logger.info("Using GPU for training.")
        else:
            logger.info("Using CPU for training.")
        '''
            
        logger.info(f"Using device: {device}, n_jobs: {n_jobs}")
        
        ################################ EN TEST ################################

        # Import Data
        logger.info("Loading data...")
        df_X, df_y = load_data(cfg)
        df_y_enc = df_y.copy()

        mcfg = cfg['model']
        '''
        logger.info("Configuring XGBoost parameters...")
        params = mcfg.get('params', {})

        xgb_args = dict(
            #use_label_encoder=False,
            eval_metric='mlogloss',
            tree_method=mcfg.get('tree_method', 'hist'),
            **params
        )
        if device == 'gpu' or device == 'cuda':
            xgb_args['tree_method'] = 'hist'
            xgb_args['gpu_id'] = mcfg.get('gpu_id', 0)
            logger.info("Using GPU for XGBoost")
        else:
            logger.info("Using CPU for XGBoost")
        '''
        method = mcfg.get("method", "level")
        global_random_state = mcfg.get("random_state", None)

        # Création des modèles
        family_cfg = mcfg.get("family_model", mcfg)
        label_cfg = mcfg.get("label_model", mcfg)

        family_estimator = create_model(family_cfg, global_random_state)
        label_estimator  = create_model(label_cfg, global_random_state)
        
        # Cross-validation
        cvp = cfg.get('cv', None)

        # sample weights
        use_sample_weights = mcfg.get('use_sample_weights', None)
        
        if cvp is not None:
            cv = StratifiedKFold(
                n_splits=cvp.get('n_splits', 5),
                shuffle=cvp.get('shuffle', False),
                random_state=mcfg.get('random_state', None) if cvp.get('shuffle', False) else None,
            )
            scores = []

            logger.info("Starting cross-validation...")
            
            df_y_enc['label'] = df_y_enc['label'].fillna('UNKNOWN')
            df_y_enc['family'] = df_y_enc['family'].fillna('UNKNOWN')

            for fold, (train_idx, test_idx) in enumerate(cv.split(df_X, df_y_enc['label'])):
                X_tr, X_te = df_X.iloc[train_idx], df_X.iloc[test_idx]
                y_tr, y_te = df_y_enc.iloc[train_idx], df_y_enc.iloc[test_idx]

                X_tr = np.log1p(X_tr)
                X_te = np.log1p(X_te)
                
                logger.info(f"Training fold {fold}...")

                clf = HierarchicalClassifier(
                    family_estimator=family_estimator,
                    label_estimator=label_estimator,
                    method=method,
                    random_state=mcfg.get("random_state", None)
                )
                '''
                clf = HierarchicalClassifier(
                    family_estimator=XGBClassifier(**xgb_args),
                    label_estimator=XGBClassifier(**xgb_args),
                    method=method,
                    random_state=mcfg.get('random_state', None)
                )
                '''

                if use_sample_weights is not None:
                    logger.info(f"Computing sample weights for fold {fold} using method: {use_sample_weights}")
                    sample_weights = compute_sample_weights(y_tr['label'], method=use_sample_weights)
                    clf.fit(X_tr, y_tr, sample_weight=sample_weights)
                else:
                    clf.fit(X_tr, y_tr)

        # Predictions
                y_pred = clf.predict(X_te)
                fam_probas = clf.predict_family_proba(X_te)
                lab_probas = clf.predict_label_proba(X_te)
                # predict() already returns decoded label names
                y_pred = list(y_pred)

                # Results DataFrame
                df_fam = pd.DataFrame(fam_probas, index=X_te.index)
                df_fam.columns = [f"proba_family_{clf.inv_mapping_family_[int(c)]}" for c in df_fam.columns]
                df_lab = pd.DataFrame(lab_probas, index=X_te.index)
                df_lab.columns = [f"proba_label_{clf.inv_mapping_label_[int(c)]}" for c in df_lab.columns]
                # y_te holds the original (non-encoded) family/label names
                df_true = pd.DataFrame({
                    'true_family': y_te['family'],
                    'true_label':  y_te['label']
                }, index=X_te.index)

                df_out = pd.concat([df_fam, df_lab, df_true], axis=1)
                df_out.to_csv(out_dir / f"predictions_fold_{fold}.csv")

                # Metrics
                scores.append({
                    'fold': fold,
                    'accuracy': accuracy_score(y_te['label'], y_pred),
                    'precision': precision_score(y_te['label'], y_pred, average='macro'),
                    'recall': recall_score(y_te['label'], y_pred, average='macro'),
                    'f1': f1_score(y_te['label'], y_pred, average='macro')
                })
                logger.info(f"Fold {fold} — accuracy: {scores[-1]['accuracy']:.4f}")

            # Save CV scores
            pd.DataFrame(scores).to_csv(out_dir / 'cv_scores.csv', index=False)

        # Final training and model save
        logger.info("Training on full dataset...")

        clf_full = HierarchicalClassifier(
            family_estimator=family_estimator,
            label_estimator=label_estimator,
            method=method,
            random_state=mcfg.get("random_state", None)
        )
        '''
        clf_full = HierarchicalClassifier(
            family_estimator=XGBClassifier(**xgb_args),
            label_estimator=XGBClassifier(**xgb_args),
            method=method,
            random_state=mcfg.get('random_state', 42)
        )
        '''
        df_X = np.log1p(df_X)  # Log transform features 

        start_time = time.time()

        if use_sample_weights is not None:
            sample_weights = compute_sample_weights(df_y_enc['label'], method=use_sample_weights)
            clf_full.fit(df_X, df_y_enc, sample_weight=sample_weights)
        else:
            clf_full.fit(df_X, df_y_enc)

        elapsed = time.time() - start_time
        logger.info(f"Training ended. Time : {elapsed:.2f} seconds ({elapsed/60:.2f} min)")

        dump(clf_full, out_dir / 'my-model.skops')

        if method == 'level' and isinstance(clf_full.family_estimator_, XGBClassifier) and isinstance(clf_full.label_estimator_, XGBClassifier):
            family_booster = clf_full.family_estimator_.get_booster()
            label_booster = clf_full.label_estimator_.get_booster()

            # === LIST OF IMPORTANCE TYPES TO EXTRACT ===
            importance_types = ['weight', 'gain', 'cover', 'total_gain', 'total_cover']

            # === RECOVERING FEATURE NAMES ===
            feature_names = family_booster.feature_names  # identiques pour les deux modèles
    
            # === INITIALIZING FINAL DATAFRAME ===
            df = pd.DataFrame({'feature': feature_names})
            df.set_index('feature', inplace=True)

            # === EXTRACTING IMPORTANCES FOR EACH TYPE AND MODEL ===
            for imp_type in importance_types:
                imp1 = family_booster.get_score(importance_type=imp_type)
                imp2 = label_booster.get_score(importance_type=imp_type)

                # Filling columns with default values 0.0 if missing
                df[f'model1_{imp_type}'] = [imp1.get(f, 0.0) for f in feature_names]
                df[f'model2_{imp_type}'] = [imp2.get(f, 0.0) for f in feature_names]

            # === SAVE TO CSV ===
            df.to_csv(out_dir / "feature_importance_full_comparison.csv")


        # Save used config
        with open(out_dir / 'used_config.yaml', 'w') as f:
            yaml.dump(cfg, f)

        logger.info(f"Training complete. Results in: {out_dir}")
    finally:
        # Clean up logger
        if file_handler:
            logger.removeHandler(file_handler)
            file_handler.close()
