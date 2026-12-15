# src/HECTOR/predict.py
"""
Prediction entrypoint for the HECTOR package.

Command-line usage after installation:
    predict \
        --input-path  PATH/TO/FEATURES.csv \
        --metadata    PATH/TO/METADATA.csv \
        --model       PATH/TO/MODEL_FILE_OR_DIR \
        --output-dir  PATH/TO/PREDICTION_RESULTS

Options:
    --input-path, -i   (required) Path to the CSV file containing features to predict.
    --metadata, -d     (optional) Path to the CSV file containing metadata.
    --model, -m        (required) Path to the .skops model file, or a directory containing my-model.skops.
    --output-dir, -o   (required) Directory where prediction results will be saved.
"""
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from skops.io import get_untrusted_types, load

# from HECTOR.HierarchicalClassifier import HierarchicalClassifier


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    return logging.getLogger(__name__)

def harmonize_features(x, out_dir, logger, clf, verbose=False):
    """
    Harmonize the gene expression DataFrame `x` with the expected features from mean_expression_per_gene.csv.
    
    - Only keep columns in x that are also in mean_expression_per_gene.csv
    - For missing genes, fill with the corresponding mean expression value
    - Return a DataFrame with all genes in the same order as in mean_expression_per_gene.csv
    """
    if verbose:
        logger.info("Harmonizing input dataset with reference gene list...")

    # Load mean values
    #if clf.features_names_ is not None:
    features = clf.features_names_.copy()
    default_values = pd.Series(0.0, index=features)
    logger.warning("Using default value of 0.0 for missing genes.")
    
    # Common columns
    present_features = [gene for gene in features if gene in x.columns]
    missing_features = [gene for gene in features if gene not in x.columns]
    
    if verbose:
        logger.info(f"{len(present_features)} features found in input.")
        logger.info(f"{len(missing_features)} features missing and will be imputed.")
    
    pd.DataFrame(missing_features).to_csv(out_dir / "missing_features.csv") # for checking later with SHAP
    
    # Keep present columns
    x_subset = x[present_features].copy()
    
    # Add missing columns in a single operation
    missing_df = pd.DataFrame({
        gene: default_values[gene] for gene in missing_features
    }, index=x.index)
    
    # Concatenate present and missing columns
    x_subset = pd.concat([x_subset, missing_df], axis=1)
    
    # Reorder columns
    x_subset = x_subset[features]

    return x_subset

def main(input_path: str,
         model: str,
         output_dir: str,
         metadata: str|None = None,
         transpose: bool = True):
    logger = setup_logger()
    file_handler = None
    try:
        start_time = time.time()

        input_path = Path(input_path)
        metadata = Path(metadata) if metadata else None
        model = Path(model)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save logs to file : predict.log
        file_handler = logging.FileHandler(output_dir / "predict.log")
        file_handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(file_handler)

        # Load model
        # Accept either the model file or a directory containing my-model.skops
        model_file = model / "my-model.skops" if model.is_dir() else model
        if not model_file.is_file():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        # Only load models from trusted sources: all types found in the file are trusted
        unknown_types = get_untrusted_types(file=model_file)
        logger.warning(f"Trusting {len(unknown_types)} custom types from {model_file}: {unknown_types}")
        clf = load(model_file, trusted=unknown_types)
        logger.info("Model loaded.")
        logger.info(f"Model type: {type(clf)} with :\n\t- {clf.family_estimator_.__class__.__name__} for family\n\t- {clf.label_estimator_.__class__.__name__} for label.")

        # Load input data
        df_X = pd.read_csv(input_path, index_col=0)
        if transpose:
            df_X = df_X.T

        df_X_harmonized = harmonize_features(df_X, output_dir, logger, clf, verbose=True)

        df_X_harmonized = np.log1p(df_X_harmonized)

        # Predictions
        logger.info("Starting hierarchical predictions...")

        full_preds = clf.predict_full(df_X_harmonized)
        fam_probas = clf.predict_family_proba(df_X_harmonized)

        if clf.method == "level":
            # Simple and direct
            lab_probas = clf.predict_label_proba(df_X_harmonized)
            df_lab = pd.DataFrame(lab_probas, index=df_X_harmonized.index)
            df_lab.columns = [f"proba_label_{clf.inv_mapping_label_[int(c)]}" for c in range(len(df_lab.columns))]
    
        else:
            # 'family' mode: merge probabilities with inverse mappings
            logger.info("Merging per-family label probabilities with inverse mappings...")
            
            fam_label_probas = clf.get_all_family_label_probas(df_X_harmonized)
    
            # Global set of true labels (all labels across all families)
            all_labels = []
            for fam, inv_map in clf.inv_mapping_label_.items():
                all_labels.extend(inv_map.values())
            all_labels = sorted(set(all_labels))
    
            # Global probability DataFrame (default to 0.0)
            df_lab = pd.DataFrame(0.0, index=df_X_harmonized.index, columns=all_labels)
    
            # Inject probabilities with correct inverse mapping
            for fam, df_sub in fam_label_probas.items():
                fam_name = clf.inv_mapping_family_.get(fam, fam)
                inv_map = clf.inv_mapping_label_.get(fam_name, {})
    
                # Rename local columns 0..N to global true labels
                renamed_df = df_sub.rename(columns=inv_map)
                # Reindex to align exactly with df_lab
                renamed_df.index = df_lab.index
                # Inject into df_lab
                df_lab.update(renamed_df)
    
            logger.info("All family probabilities merged successfully.")
            # Rename columns to common format
            df_lab.columns = [f"proba_label_{lbl}" for lbl in df_lab.columns]

        # Combine all predictions into a single DataFrame
        df_full = pd.DataFrame(full_preds, index=df_X_harmonized.index)

        df_fam = pd.DataFrame(fam_probas, index=df_X_harmonized.index)
        df_fam.columns = [f"proba_family_{clf.inv_mapping_family_[int(c)]}" for c in range(len(df_fam.columns))]

        # Log shapes of the prediction DataFrames
        logger.info(f"Predictions computed: {df_full.shape[0]} samples")
        logger.info(f"Label proba shape: {df_lab.shape}")
        logger.info(f"Family proba shape: {df_fam.shape}")

        # Load metadata file (optional)
        if metadata is not None:
            df_metadata = pd.read_csv(metadata, index_col=0, header=0)
            
            # Check that indices match
            if set(df_metadata.index.astype(str)) != set(df_X_harmonized.index):
                metadata_only = set(df_metadata.index) - set(df_X_harmonized.index)
                data_only = set(df_X_harmonized.index) - set(df_metadata.index)

                msg = "Indices of metadata do not match those of the input data.\n"
                if metadata_only:
                    msg += f"→ Present in metadata only: {sorted(metadata_only)[:10]}"
                    if len(metadata_only) > 10:
                        msg += f" (+{len(metadata_only) - 10} more)"
                    msg += "\n"
                if data_only:
                    msg += f"→ Present in data only: {sorted(data_only)[:10]}"
                    if len(data_only) > 10:
                        msg += f" (+{len(data_only) - 10} more)"
                raise ValueError(msg)
            # Add metadata columns to output
            df_out = pd.concat([df_full, df_fam, df_lab, df_metadata], axis=1)
        else:
            df_out = pd.concat([df_full, df_fam, df_lab], axis=1)

        # Save predictions
        df_out.index.name = 'sample_id'  # Set index name for clarity
        df_out.reset_index(inplace=True)  # Reset index to make sample_id a column
        df_out.to_csv(output_dir / 'predictions.csv')

        elapsed = time.time() - start_time
        logger.info(f"Predictions ended. Time : {elapsed:.2f} seconds ({elapsed/60:.2f} min)")

        logger.info(f"Predictions saved to {output_dir / 'predictions.csv'}")
    finally:
        # Clean up logger
        if file_handler:
            logger.removeHandler(file_handler)
            file_handler.close()

