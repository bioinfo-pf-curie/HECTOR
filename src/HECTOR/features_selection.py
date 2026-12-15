import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier as skRF
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    VarianceThreshold,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from upsetplot import UpSet, from_indicators

# GPU RAPIDS
try:
    from cuml.linear_model import Lasso as cuLasso
    from cuml.preprocessing import StandardScaler as cuStandardScaler
    from cuml.ensemble import RandomForestClassifier as cuRF
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    print("cuML not found, GPU methods will fallback to CPU.")

class GeneSelector:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.X_t = np.log1p(X).T  # samples x features

    # ---------------- Filter methods ----------------

    def variance_threshold_selection(self, threshold=0.01):
        print("Running Variance Threshold Selection...")
        selector = VarianceThreshold(threshold=threshold)
        X_selected = selector.fit_transform(self.X_t)
        selected_features = self.X.index[selector.get_support()]
        print(f"Selected {X_selected.shape[1]} features with variance threshold > {threshold}.")
        return X_selected, selected_features

    def anova_selection(self, k=500):
        print("Running ANOVA Selection...")
        selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = selector.fit_transform(self.X_t, self.y)
        selected_features = self.X.index[selector.get_support()]
        print(f"Selected {X_selected.shape[1]} features with ANOVA.")
        return X_selected, selected_features

    def mutual_info_selection(self, k=500):
        print("Running Mutual Information Selection...")
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
        X_selected = selector.fit_transform(self.X_t, self.y)
        selected_features = self.X.index[selector.get_support()]
        print(f"Selected {X_selected.shape[1]} features with Mutual Information.")
        return X_selected, selected_features

    # ---------------- Wrapper ----------------

    def rfe_selection(self, n_features_to_select=500, estimator=None):
        print("Running RFE Selection...")
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        selector = RFE(estimator, n_features_to_select=n_features_to_select, step=0.1)
        X_selected = selector.fit_transform(self.X_t, self.y)
        selected_features = self.X.index[selector.get_support()]
        print(f"Selected {X_selected.shape[1]} features with RFE.")
        return X_selected, selected_features

    # ---------------- Embedded ----------------

    def lasso_selection(self, alpha=0.01):
        print("Running Lasso Selection...")
        if GPU_AVAILABLE:
            print("Using GPU for Lasso selection.")
            X_gpu = self.X_t.astype('float32')
            X_scaled = cuStandardScaler().fit_transform(X_gpu)
            lasso = cuLasso(alpha=alpha)
            lasso.fit(X_scaled, self.y.astype('float32'))
            mask = lasso.coef_ != 0
            selected_features = self.X.index[mask]
            X_selected = X_scaled[:, mask]
        else:
            print("Using CPU for Lasso selection.")
            X_scaled = StandardScaler().fit_transform(self.X_t)
            from sklearn.linear_model import Lasso
            lasso = Lasso(alpha=alpha)
            lasso.fit(X_scaled, self.y)
            mask = lasso.coef_ != 0
            selected_features = self.X.index[mask]
            X_selected = X_scaled[:, mask]
        print(f"Selected {X_selected.shape[1]} features with Lasso (alpha={alpha}).")
        return X_selected, selected_features

    def random_forest_selection(self, top_percentile=25):
        print("Running Random Forest Selection...")
        if GPU_AVAILABLE:
            print("Using GPU for Random Forest selection.")
            X_gpu = self.X_t.astype('float32')
            rf = cuRF(n_estimators=500)
            rf.fit(X_gpu, self.y.astype('int32'))
            importances = rf.feature_importances_.get()
            threshold = np.percentile(importances, 100 - top_percentile)
            mask = importances >= threshold
            selected_features = self.X.index[mask]
            X_selected = X_gpu[:, mask]
        else:
            print("Using CPU for Random Forest selection.") 
            rf = skRF(n_estimators=500, n_jobs=-1)
            rf.fit(self.X_t, self.y)
            importances = rf.feature_importances_
            threshold = np.percentile(importances, 100 - top_percentile)
            mask = importances >= threshold
            selected_features = self.X.index[mask]
            X_selected = self.X_t.iloc[:, mask]
        print(f"Selected {X_selected.shape[1]} features with Random Forest (top {top_percentile}%).")
        return X_selected, selected_features

    # ---------------- Run all methods with consensus ----------------

    def run_all(self, k_filter=5000, n_rfe=5000, lasso_alpha=0.01, rf_percentile=25,
            consensus_threshold=3, plot=True,
            save_csv_prefix=None, heatmap=True):
        print("Starting all feature selection methods sequentially...")

        methods = {
            'VarianceThreshold': lambda: self.variance_threshold_selection()[1],
            'ANOVA': lambda: self.anova_selection(k=k_filter)[1],
            'MutualInfo': lambda: self.mutual_info_selection(k=k_filter)[1],
            'RFE': lambda: self.rfe_selection(n_features_to_select=n_rfe)[1],
            'Lasso': lambda: self.lasso_selection(alpha=lasso_alpha)[1],
            'RandomForest': lambda: self.random_forest_selection(top_percentile=rf_percentile)[1]
        }

        results = pd.DataFrame(index=self.X.index)

        for method_name, method_func in methods.items():
            selected_features = method_func()
            results[method_name] = 0
            results.loc[selected_features, method_name] = 1
            print(f"{method_name} completed, {len(selected_features)} features selected.")

        #if plot:
        #    print("Plotting UpSet plot...")
        #    GeneSelector.plot_upset(results, list(methods.keys()), save_path=f"{save_csv_prefix}_upset.png" if save_csv_prefix else None)

        results['ConsensusScore'] = results.sum(axis=1)
        robust_genes = results[results['ConsensusScore'] >= consensus_threshold].index.tolist()
        print(f"Consensus calculated. {len(robust_genes)} robust genes selected.")

        if plot:
            print("Plotting consensus histogram...")
            plt.figure(figsize=(8,5))
            results['ConsensusScore'].hist(
                bins=np.arange(0, results['ConsensusScore'].max()+2)-0.5, rwidth=0.8
            )
            plt.xlabel('Consensus score (number of methods)')
            plt.ylabel('Number of genes')
            plt.title('Distribution of gene consensus score')
            plt.tight_layout()
            plt.savefig(f"{save_csv_prefix}_consensus_hist.png", dpi=300)
            plt.close()

        if heatmap:
            print("Plotting heatmap of selected features...")
            plt.figure(figsize=(10, min(15, len(results)//50)))
            sns.heatmap(results[methods.keys()], cmap='Blues', cbar=True)
            plt.xlabel('Methods')
            plt.ylabel('Genes')
            plt.title('Heatmap of gene consensus by method')
            plt.tight_layout()
            plt.savefig(f"{save_csv_prefix}_consensus_heatmap.png", dpi=300)
            plt.close()

        if save_csv_prefix:
            print(f"Saving results to CSV with prefix '{save_csv_prefix}'...")
            results.to_csv(f'{save_csv_prefix}_all_methods.csv')
            pd.Series(robust_genes).to_csv(f'{save_csv_prefix}_robust_genes.csv', index=False)
            print("CSV files saved.")

        return results, robust_genes

    def plot_upset(results, methods, save_path=None):
        """
        Generates an UpSet plot from the GeneSelector results DataFrame.
        
        Parameters
        ----------
        results : pd.DataFrame
            Results containing binary columns (0/1) for each method.
        methods : list
            List of methods to include in the UpSet (e.g., ["ANOVA", "MutualInfo", "Lasso"]).
        save_path : str or None
            Path to save the figure (png). If None → just display.
        """
        
        # Construire un objet pour UpSet
        data = from_indicators(methods, results[methods])

        # Créer l’UpSet plot
        upset = UpSet(data, subset_size='count', show_counts=True, sort_by='cardinality')
        upset.plot()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
        else:
            plt.savefig("upset_plot.png", dpi=300, bbox_inches="tight")
        plt.close()
    
def main(xpath, ypath, on='label'):
    # Load data
    X = pd.read_csv(xpath, index_col=0, compression='gzip')
    print(X)
    y = pd.read_csv(ypath, index_col=0, header=None, names=['family','label'])
    print(y)

    # To be seen if we should filter genes with zero or low variance before performing other selections
    # or if we keep VarianceThreshold as one selection method among others in the consensus
    #X_clean = VarianceThreshold(threshold=0).fit_transform(X.T).T

    if on == 'label':
        y = y[['label']].squeeze()
        le = LabelEncoder()
        y = le.fit_transform(y)
        print(y)
    elif on == 'family':
        y = y[['family']].squeeze()
        le = LabelEncoder()
        y = le.fit_transform(y)
        print(y)
    else:
        raise ValueError("Parameter 'on' must be either 'label' or 'family'.")

    selector = GeneSelector(X, y)
    print("Running feature selection...")
    results, robust_genes = selector.run_all(
        k_filter=5000,
        n_rfe=5000,
        lasso_alpha=0.01,
        rf_percentile=25,
        consensus_threshold=3,
        plot=True,
        save_csv_prefix='feature_selection_met500',
        heatmap=True
    )

    print(f"Selected {len(robust_genes)} robust genes.")
    return results, robust_genes
