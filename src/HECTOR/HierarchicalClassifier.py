import sys
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_array, check_is_fitted


class HierarchicalClassifier(BaseEstimator, ClassifierMixin):
    """
    HierarchicalClassifier: A hierarchical multi-level classifier compatible with Scikit-Learn >=1.2 and XGBoost >=2.1

    This estimator supports hierarchical classification by first predicting a 'family' (coarse class)
    and then a 'label' (fine class), using either a single label estimator ('level' method) or
    a separate label estimator per family ('family' method)

    Features:
      - fit(X, y): Train the classifier with features X and hierarchical labels y (must include 'family' and 'label' columns)
      - predict(X): Predict the most likely label for each sample
      - predict_proba(X): Predict probability distributions over all possible labels
      - predict_family_proba(X): Predict probability distributions over families
      - predict_label_proba(X): Predict probability distributions over labels (per family)
      - predict_top_k(X, k=3, apply_family_filter=True): Return the top-k label predictions per sample
      - predict_full(X): Return detailed predictions including family, label, and their probabilities

    Versioning:
      - Captures and stores the versions of Scikit-Learn and XGBoost used for training (self._sklearn_version_, self._xgboost_version_)

    Parameters:
      - family_estimator: Estimator for predicting the family
      - label_estimator: Estimator for predicting the label
      - method: 'level' (single label estimator) or 'family' (one label estimator per family)
      - random_state: Random seed for reproducibility
      - estimator_params: Additional parameters for the estimators

    """

    def __init__(self,
                 family_estimator,
                 label_estimator,
                 method: str = 'level',
                 random_state: int = None,
                 **estimator_params):
        """
        Initialize the HierarchicalClassifier.

        Parameters:
            family_estimator: Estimator for predicting the family (coarse class)
            label_estimator: Estimator for predicting the label (fine class)
            method (str): 'level' for a single label estimator, 'family' for one label estimator per family
            random_state (int, optional): Random seed for reproducibility
            **estimator_params: Additional parameters for the estimators, passed as dicts under 'family' and/or 'label'
        """
        if not isinstance(family_estimator, BaseEstimator):
            raise ValueError("family_estimator must be a Scikit-Learn estimator")
        if not isinstance(label_estimator, BaseEstimator):
            raise ValueError("label_estimator must be a Scikit-Learn estimator")
        if not isinstance(estimator_params, dict):
            raise ValueError("estimator_params must be a dictionary of parameters")
        
        if method not in ('level', 'family'):
            raise ValueError(f"Unknown method: {method!r} (expected 'level' or 'family')")
        self.family_estimator = family_estimator
        self.label_estimator = label_estimator
        self.method = method
        self.random_state = random_state
        self.estimator_params = estimator_params

        # Classifier version
        self.version = '0.1'

        # Python package version
        self.python_version = sys.version

        # Build date (model instantiation time)
        self.build_date = datetime.now().isoformat()

    def fit(self, X, y, *args, **kwargs):
        """
        Fit the HierarchicalClassifier to the training data.
        """
        # Validation X
        #X = check_array(X, accept_sparse=False)

        # Prepare y
        if isinstance(y, pd.DataFrame):
            y_df = y.copy()
        else:
            y_df = pd.DataFrame(y)
        # If columns have no explicit names (0,1), rename them
        if list(y_df.columns)[:2] == [0, 1]:
            y_df.columns = ['family', 'label'] + list(y_df.columns[2:])

        if not {'family', 'label'}.issubset(y_df.columns):
            raise ValueError("y must be a DataFrame (or array Nx2) with ['family','label'] columns")

        # Capture versions for serialization
        self._sklearn_version_ = sklearn.__version__

        # Save features names
        self.features_names_ = X.columns.tolist()
        self.n_samples_ = X.shape[0]

        # Parameters with random_state
        fam_params = self.estimator_params.get('family', {}).copy()
        lbl_params = self.estimator_params.get('label', {}).copy()

        # Clonage
        self.family_estimator_ = clone(self.family_estimator).set_params(**fam_params)
        if self.method == 'level':
            self.label_estimator_ = clone(self.label_estimator).set_params(**lbl_params)
        else:
            families = y_df['family'].unique()
            self.label_estimator_ = {
                fam: clone(self.label_estimator).set_params(**lbl_params)
                for fam in families
            }

        # Save mappings if model is xgboost
        mapping_family = {v: k for k, v in enumerate(y_df['family'].unique())}
        self.mapping_family_ = mapping_family
        self.inv_mapping_family_ = {v: k for k, v in mapping_family.items()}
        if self.method == 'level':
            #mapping_label = {v: k for k, v in self.label_estimator_.classes_.items()}
            mapping_label = {v: k for k, v in enumerate(y_df['label'].unique())}
            self.mapping_label_ = mapping_label
            self.inv_mapping_label_ = {v: k for k, v in mapping_label.items()}
        elif self.method == 'family':
            self.mapping_label_ = {}
            self.inv_mapping_label_ = {}
            for fam, est in self.label_estimator_.items():
                # We get the labels for each family
                labels_fam = y_df.loc[y_df['family'] == fam, 'label'].unique()
            for fam, est in self.label_estimator_.items():
                # We get the labels for each family
                labels_fam = y_df.loc[y_df['family'] == fam, 'label'].unique()
                mapping_label = {v: k for k, v in enumerate(labels_fam)}
                self.mapping_label_[fam] = mapping_label
                if isinstance(est, xgb.XGBClassifier) and len(self.mapping_label_[fam]) == 2:
                    self.label_estimator_[fam].set_params(objective='binary:logistic')
                self.inv_mapping_label_[fam] = {v: k for k, v in mapping_label.items()}


        # Encode y
        df_y_enc = y.copy()
        
        if self.method == 'level':
            df_y_enc['label'] = df_y_enc['label'].map(mapping_label)
        elif self.method == 'family':
            #df_y_enc['label'] = df_y_enc.apply(lambda x: self.mapping_label_[x['family']].get(x['labeml'], -1), axis=1)
            df_y_enc['label'] = [
                self.mapping_label_[fam].get(lab, -1)
                for fam, lab in zip(df_y_enc['family'], df_y_enc['label'])
            ]

        df_y_enc['family'] = df_y_enc['family'].map(mapping_family)

        # Train family estimator
        self.family_estimator_.fit(X, df_y_enc['family'], *args, **kwargs)

        if self.method == 'level':
            self.label_estimator_.fit(X, df_y_enc['label'], *args, **kwargs)
            self.label_classes_ = list(self.label_estimator_.classes_)
        else:
            self.label_encoders_ = {}
            self.label_classes_ = {}
            self.label_estimator_ = {
                self.mapping_family_.get(fam, fam): est for fam, est in self.label_estimator_.items()
            }
            for fam, est in self.label_estimator_.items():
                mask = (df_y_enc['family'] == fam)
                X_sub = X[mask]
                y_sub = df_y_enc.loc[mask, 'label']
                labs = sorted(y_sub.unique())
                enc = {lab: i for i, lab in enumerate(labs)}
                self.label_encoders_[fam] = enc
                y_enc = y_sub.map(enc)
                est.fit(X_sub, y_enc, *args, **kwargs)
                self.label_classes_[fam] = labs

        # Mappings family/label
        if self.method == 'level':
            grouped = pd.DataFrame({'fam': df_y_enc['family'], 'lab': df_y_enc['label']})
            self.family_labels_ = grouped.groupby('fam')['lab'].unique().to_dict()
        else:
            self.family_labels_ = {
                fam: [self.inv_mapping_label_.get(self.inv_mapping_family_.get(fam, fam), {}).get(l, l) for l in labs]
                for fam, labs in self.label_classes_.items()
            }
        self.label_to_family_ = {l: f for f, labs in self.family_labels_.items() for l in labs}
        self.family_classes_ = list(getattr(self.family_estimator_, 'classes_', []))
        
        return self

    def _get_best_label(self, proba, labels):
        """
        Selects and returns the best label from a list of candidate labels based on their predicted probabilities.

        Args:
            proba (array-like): An array of predicted probabilities for each label in `self.label_classes_`.
            labels (list): A list of candidate labels to consider.

        Returns:
            The label from `labels` with the highest predicted probability.

        Notes:
            Assumes that `self.label_classes_` is an attribute containing all possible label classes,
            and that `proba` is indexed in the same order as `self.label_classes_`.
        """
        idxs = [self.label_classes_.index(l) for l in labels]
        best = idxs[int(np.argmax(proba[idxs]))]
        return self.label_classes_[best]

    def _global_labels(self):
        """Sorted global label list, matching the columns of `predict_proba`."""
        return sorted({l for labs in self.family_labels_.values() for l in labs})

    def compute_entropy_from_proba(self, fam_proba, lab_proba, fam_pred=None):
        """
        Compute normalized entropy metrics directly from probability arrays (no model inference).

        Parameters
        ----------
        fam_proba : array of shape (n_samples, n_families)
            Family probabilities (columns ordered as `family_classes_`).
        lab_proba : array of shape (n_samples, n_labels)
            Global label probabilities, as returned by `predict_proba`.
        fam_pred : array-like of shape (n_samples,), optional
            Predicted (encoded) family. Defaults to the argmax of `fam_proba`.

        Returns
        -------
        pd.DataFrame
            Columns: sample_id, family_pred, ent_family, ent_label, ent_in_fam, n_class, ent_hier.
            All entropies are normalized by log2 of the number of classes.
        """
        eps = 1e-10
        fam_proba = np.asarray(fam_proba, dtype=float)
        lab_proba = np.asarray(lab_proba, dtype=float)
        n = fam_proba.shape[0]
        if fam_pred is None:
            fam_pred = np.asarray(self.family_classes_)[fam_proba.argmax(axis=1)]
        fam_pred = np.asarray(fam_pred)

        def _norm_entropy(p, n_classes):
            ent = -np.sum(p * np.log2(p + eps), axis=1)
            return ent / np.log2(n_classes) if n_classes > 1 else np.zeros(p.shape[0])

        ent_family = _norm_entropy(fam_proba, fam_proba.shape[1])
        ent_label = _norm_entropy(lab_proba, lab_proba.shape[1])

        # Entropy of labels within the predicted family, after re-normalization
        global_labs = self._global_labels()
        ent_in_fam = np.zeros(n)
        n_class = np.zeros(n, dtype=int)
        for fam in np.unique(fam_pred):
            mask = fam_pred == fam
            labs = list(self.family_labels_.get(fam, []))
            if not labs:
                continue
            cols = [global_labs.index(l) for l in labs]
            p = lab_proba[np.ix_(mask, cols)]
            s = p.sum(axis=1, keepdims=True)
            p = np.divide(p, s, out=np.zeros_like(p), where=s > 0)
            ent_in_fam[mask] = _norm_entropy(p, len(cols))
            n_class[mask] = len(cols)

        return pd.DataFrame({
            'sample_id': np.arange(n),
            'family_pred': [self.inv_mapping_family_.get(f, f) for f in fam_pred],
            'ent_family': ent_family,
            'ent_label': ent_label,
            'ent_in_fam': ent_in_fam,
            'n_class': n_class,
            'ent_hier': (ent_in_fam + ent_family) / 2,
        })

    def predict_entropy_metrics(self, X):
        """
        Compute normalized entropy metrics for predictions from X.

        Runs the model once (family and global label probabilities) and delegates to
        `compute_entropy_from_proba`. If probabilities are already available, call that directly.
        """
        check_is_fitted(self, 'family_estimator_')
        if hasattr(X, 'get_data'):
            X = X.get_data()
        X = check_array(X, accept_sparse=False)
        fam_proba = self.family_estimator_.predict_proba(X)
        lab_proba = self.predict_proba(X)
        return self.compute_entropy_from_proba(fam_proba, lab_proba)

    def predict(self, X):
        """
        Predicts the most likely label for each sample in X using a hierarchical classification approach.

        Depending on the configured method ('level' or otherwise), this function either:
        - Uses a global label estimator to predict probabilities for all possible labels and selects the best label within the predicted family.
        - Uses a family-specific label estimator to predict the label for each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples to classify.

        Returns
        -------
        results : np.ndarray of shape (n_samples,)
            The predicted labels for each input sample.

        Raises
        ------
        ValueError
            If no estimator is found for a predicted family in non-'level' mode.

        Notes
        -----
        This method assumes that the classifier has already been fitted and that
        the necessary estimators and encoders are available as attributes.
        """
        # Ensure the classifier is fitted and input is valid
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        # Predict the family (coarse class) for each sample
        fam_pred = self.family_estimator_.predict(X)
        results = []
        if self.method == 'level':
            # 'level' method: use a single label estimator for all families
            proba = self.label_estimator_.predict_proba(X)
            for i, fam in enumerate(fam_pred):
                # Get the possible labels for the predicted family
                labs = list(self.family_labels_.get(fam, []))
                if labs:
                    # Select the label with the highest probability among the family's labels
                    lab_pred = self._get_best_label(proba[i], labs)
                    results.append(self.inv_mapping_label_.get(lab_pred, lab_pred))
                else:
                    # If no labels for the family, select the global best label
                    lab_pred = self.label_classes_[int(np.argmax(proba[i]))]
                    results.append(self.inv_mapping_label_.get(lab_pred, lab_pred))
        else:
            # 'family' method: use a separate label estimator for each family
            for i, fam in enumerate(fam_pred):
                est = self.label_estimator_.get(fam)
                if est is None:
                    raise ValueError(f"No estimator for family '{fam}'")
                # Predict probabilities for labels within the predicted family
                subp = est.predict_proba(X[i:i+1])[0]
                # Map back from encoded label index to original label
                inv = {v: k for k, v in self.label_encoders_[fam].items()}
                enc_lab = inv[int(np.argmax(subp))]
                fam_name = self.inv_mapping_family_.get(fam, fam)
                results.append(self.inv_mapping_label_.get(fam_name, {}).get(enc_lab, enc_lab))
        # Return the predicted labels as a numpy array
        return np.array(results)

    def predict_proba(self, X):
        """
        Predict class probabilities for the input samples X.

        This method computes the probability estimates for each class label, taking into account the hierarchical
        structure of the classifier. It first predicts the family for each sample, then either uses a global label
        estimator (if `self.method == 'level'`) or a family-specific label estimator to compute the probabilities
        for each possible label. The output is a 2D numpy array where each row corresponds to a sample and each
        column corresponds to a global label.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples for which to predict class probabilities.

        Returns
        -------
        out : ndarray of shape (n_samples, n_classes)
            The predicted probabilities for each class label. Each row sums to 1.

        Raises
        ------
        ValueError
            If no estimator is found for a predicted family.
        NotFittedError
            If the classifier instance is not fitted yet.
        """
        
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        fam_pred = self.family_estimator_.predict(X)
        global_labs = sorted({l for labs in self.family_labels_.values() for l in labs})
        out = np.zeros((X.shape[0], len(global_labs)))
        if self.method == 'level':
            full = self.label_estimator_.predict_proba(X)
            for i, fam in enumerate(fam_pred):
                for lbl in self.family_labels_.get(fam, []):
                    j = self.label_classes_.index(lbl)
                    k = global_labs.index(lbl)
                    out[i, k] = full[i, j]
        else:
            for i, fam in enumerate(fam_pred):
                est = self.label_estimator_.get(fam)
                if est is None:
                    raise ValueError(f"No estimator for family '{fam}'")
                subp = est.predict_proba(X[i:i+1])[0]
                for prob, lbl in zip(subp, self.family_labels_[fam]):
                    out[i, global_labs.index(lbl)] = prob
        return out

    def predict_family_proba(self, X):
        """
        Predicts class probabilities for the 'family' level of the hierarchical classifier.

        This method checks if the underlying family-level estimator has been fitted,
        validates the input data, and then computes the probability estimates for each
        possible family class. The probabilities for each sample are returned as a list
        of dictionaries, where each dictionary maps family class labels to their predicted
        probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples for which to predict class probabilities.

        Returns
        -------
        List[dict]
            A list of dictionaries, one per input sample. Each dictionary maps family
            class labels (as keys) to their predicted probabilities (as values).

        Raises
        ------
        NotFittedError
            If the family estimator has not been fitted yet.

        Notes
        -----
        - This method assumes that `self.family_estimator_` has a `predict_proba` method
          and that `self.family_classes_` contains the class labels in the correct order.
        - Input validation is performed to ensure that `X` is a valid array and not sparse.
        """
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        proba = self.family_estimator_.predict_proba(X)
        return [dict(zip(self.family_classes_, row)) for row in proba]

    def predict_label_proba(self, X):
        """
        Predicts the probability distribution over labels for each sample in X.

        This method supports two prediction strategies depending on the value of `self.method`:
        - If `self.method` is 'level', it uses a single label estimator to predict probabilities for all classes.
        - Otherwise, it first predicts the family for each sample using `family_estimator_`, then uses the corresponding label estimator for that family to predict label probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples for which to predict label probabilities.

        Returns
        -------
        out : list of dict
            A list where each element is a dictionary mapping label names to their predicted probabilities for each sample.

        Raises
        ------
        ValueError
            If no label estimator is found for a predicted family.

        Notes
        -----
        - The method assumes that the classifier has already been fitted.
        - The structure of `self.label_classes_` and `self.label_estimator_` depends on the training process.
        - This method is useful for hierarchical classification tasks where labels are organized by families.
        """
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        if self.method == 'level':
            proba = self.label_estimator_.predict_proba(X)
            return [dict(zip(self.label_classes_, row)) for row in proba]
        fam_pred = self.family_estimator_.predict(X)
        out = []
        for i, fam in enumerate(fam_pred):
            est = self.label_estimator_.get(fam)
            if est is None:
                raise ValueError(f"No estimator for family '{fam}'")
            subp = est.predict_proba(X[i:i+1])[0]
            out.append(dict(zip(self.family_labels_[fam], subp)))
        return out
    
    def get_all_family_label_probas(self, X):
        """
        Returns the predicted probabilities of all labels for each family model.
    
        This function does not rely on predicted families,
        but evaluates each label model (per family) on the entire X.
    
        Returns
        -------
        dict[str, pd.DataFrame]
            A dictionary where each key is a family,
            and each value is a DataFrame containing the probabilities
            of each label of this family for each sample.
        """
        check_is_fitted(self, 'label_estimator_')
    
        if self.method != 'family':
            raise ValueError("This function only applies to the 'family' method.")
    
        X = check_array(X, accept_sparse=False)
        all_probas = {}
    
        for fam, est in self.label_estimator_.items():
            # Check that the family model has a predict_proba method
            if not hasattr(est, "predict_proba"):
                raise ValueError(f"The model for family '{fam}' does not support predict_proba().")
    
            # Predict probabilities
            subp = est.predict_proba(X)
    
            # Get label names for this family
            labels = self.label_classes_[fam]
    
            # Create a results DataFrame
            df_proba = pd.DataFrame(subp, columns=labels)
            all_probas[fam] = df_proba
    
        return all_probas


    def predict_entropy(self, X, level='label'):
        """
        Predict the Shannon entropy of the probability distribution for each sample.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.
        level : str, default='label'
            The level to compute entropy for: 'label' (global labels) or 'family' (coarse classes).
            
        Returns
        -------
        entropy : np.ndarray of shape (n_samples,)
            The computed entropy for each sample.
        """
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        
        if level == 'family':
            proba = self.family_estimator_.predict_proba(X)
        elif level == 'label':
            proba = self.predict_proba(X)
        else:
            raise ValueError(f"Unknown level: {level!r} (expected 'label' or 'family')")
            
        # Calculate Shannon entropy: -sum(p * log2(p))
        # Use np.where to handle log2(0) cases by replacing 0s with 1s (since 0*log(1)=0)
        return -np.sum(proba * np.log2(np.where(proba > 0, proba, 1)), axis=1)


    def predict_top_k(self, X, k=3, apply_family_filter=True):
        """
        Predicts the top-k most probable labels for each sample in X, optionally filtering predictions by family.

        This method first predicts the family for each input sample using the fitted family estimator. 
        Depending on the classification method ('level' or otherwise), it then predicts label probabilities:
          - If 'level' method: Uses a global label estimator to predict probabilities for all possible labels.
            If `apply_family_filter` is True, only labels belonging to the predicted family are considered.
          - Otherwise: Uses a family-specific label estimator to predict probabilities for labels within the predicted family.

        For each sample, the method returns the top-k labels with the highest predicted probabilities, along with their scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples for which to predict labels.
        k : int, default=3
            The number of top labels to return for each sample.
        apply_family_filter : bool, default=True
            Whether to restrict label predictions to those belonging to the predicted family (only used if method is 'level').

        Returns
        -------
        top_k : list of list of tuples
            For each input sample, a list of (label, probability) tuples for the top-k predicted labels.

        Raises
        ------
        ValueError
            If no estimator is found for a predicted family.
        NotFittedError
            If the family estimator has not been fitted.

        Notes
        -----
        - Assumes that the classifier has been fitted and that all required estimators and label mappings are available.
        - The structure of label_classes_ and family_labels_ must be compatible with the chosen method.
        """
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        fam_pred = self.family_estimator_.predict(X)
        top_k = []
        for i in range(X.shape[0]):
            if self.method == 'level':
                proba = self.label_estimator_.predict_proba(X)[i]
                if apply_family_filter:
                    labs = list(self.family_labels_.get(fam_pred[i], []))
                    idxs = [self.label_classes_.index(l) for l in labs]
                else:
                    idxs = list(range(len(self.label_classes_)))
                scores = proba[idxs]
                order = np.argsort(scores)[::-1][:k]
                top_k.append([(self.inv_mapping_label_.get(self.label_classes_[idxs[j]], self.label_classes_[idxs[j]]), scores[j]) for j in order])
            else:
                est = self.label_estimator_.get(fam_pred[i])
                if est is None:
                    raise ValueError(f"No estimator for family '{fam_pred[i]}'")
                subp = est.predict_proba(X[i:i+1])[0]
                labs = self.family_labels_[fam_pred[i]]
                order = np.argsort(subp)[::-1][:k]
                top_k.append([(labs[j], subp[j]) for j in order])
        return top_k

    def predict_full(self, X):
        """
        Predicts both the family and label for each sample in X, along with their associated probabilities.

        This method first predicts the family for each input sample using the fitted family estimator.
        It then predicts the label within the predicted family, using either a global label estimator
        (if self.method == 'level') or a family-specific label estimator. For each sample, it returns
        a dictionary containing:
            - 'family': the predicted family class,
            - 'family_proba': the probability associated with the predicted family,
            - 'label': the predicted label within the family,
            - 'label_proba': the probability associated with the predicted label.

        The method handles two approaches for label prediction:
            1. 'level' method: Uses a global label estimator and restricts possible labels to those
               belonging to the predicted family.
            2. Otherwise: Uses a separate label estimator for each family.

        Args:
            X (array-like): Input data to predict, shape (n_samples, n_features).

        Returns:
            list of dict: For each sample, a dictionary with keys 'family', 'family_proba', 'label', and 'label_proba'.

        Raises:
            NotFittedError: If the family estimator has not been fitted.
            ValueError: If input X is not in the correct format.
        """
        check_is_fitted(self, 'family_estimator_')
        X = check_array(X, accept_sparse=False)
        fam_pred = self.family_estimator_.predict(X)
        fam_proba = self.family_estimator_.predict_proba(X)
        full = []
        for i in range(X.shape[0]):
            fam = fam_pred[i]
            fpro = fam_proba[i][self.family_classes_.index(fam)]
            if self.method == 'level':
                lab_proba = self.label_estimator_.predict_proba(X)[i]
                labs = list(self.family_labels_.get(fam, []))
                if labs:
                    lab = self._get_best_label(lab_proba, labs)
                    lpro = lab_proba[self.label_classes_.index(lab)]
                    lab = self.inv_mapping_label_.get(lab, lab)
                else:
                    print("No labels for family, taking global best")
                    idx = int(np.argmax(lab_proba)) 
                    lab = self.label_classes_[idx]
                    lpro = lab_proba[idx]
                    lab = self.inv_mapping_label_.get(lab, lab)
            else:
                est = self.label_estimator_.get(fam)
                subp = est.predict_proba(X[i:i+1])[0]
                labs = self.label_classes_[fam]
                idx = int(np.argmax(subp))
                lab, lpro = labs[idx], subp[idx]
                lab = self.inv_mapping_label_.get(self.inv_mapping_family_.get(fam, fam), {}).get(lab, lab)
            
            fam = self.inv_mapping_family_.get(fam, fam)
            
            full.append({
                'family_pred': fam,
                'family_proba': fpro,
                'label_pred': lab,
                'label_proba': lpro
            })
        return full

    def explain_samples(self, X):
        """
        Compute SHAP explanations for the family and label estimators.

        Requires the optional `shap` package and tree-based estimators.

        Parameters
        ----------
        X : array-like or pd.DataFrame of shape (n_samples, n_features)
            Samples to explain. Columns must follow the training features.

        Returns
        -------
        dict
            - 'family': shap.Explanation of the family estimator for all samples.
            - 'label': if method == 'level', a shap.Explanation of the label
              estimator for all samples. Otherwise a dict
              {family_name: (indices, shap.Explanation)} where `indices` are the
              positions in X of the samples predicted in that family, and the
              Explanation is computed with that family's label estimator.
        """
        try:
            import shap
        except ImportError as e:
            raise ImportError("explain_samples requires the 'shap' package.") from e

        check_is_fitted(self, 'family_estimator_')
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(check_array(X, accept_sparse=False), columns=self.features_names_)
        else:
            X = X[self.features_names_]

        explanation_fam = shap.TreeExplainer(self.family_estimator_)(X)

        if self.method == 'level':
            explanation_lab = shap.TreeExplainer(self.label_estimator_)(X)
        else:
            fam_pred = np.asarray(self.family_estimator_.predict(X))
            explanation_lab = {}
            for fam in np.unique(fam_pred):
                est = self.label_estimator_.get(fam)
                if est is None:
                    raise ValueError(f"No estimator for family '{fam}'")
                indices = np.where(fam_pred == fam)[0]
                name = self.inv_mapping_family_.get(fam, fam)
                explanation_lab[name] = (indices, shap.TreeExplainer(est)(X.iloc[indices]))

        return {"family": explanation_fam, "label": explanation_lab}
