import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif

class ExactDuplicateRemover(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X doit être un DataFrame pandas.")

        hashes = pd.util.hash_pandas_object(
            X.T,
            index=False
        )

        keep_indices = []
        groups = {}

        for idx, hash_value in enumerate(hashes):
            if hash_value not in groups:
                groups[hash_value] = []
                keep_indices.append(idx)
                groups[hash_value].append(idx)
            else:
                reference_idx = groups[hash_value][0]

                if not np.array_equal(
                    X.iloc[:, reference_idx].to_numpy(),
                    X.iloc[:, idx].to_numpy(),
                    equal_nan=True
                ):
                    keep_indices.append(idx)

        self.keep_indices_ = np.array(keep_indices)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.feature_names_out_ = self.feature_names_in_[self.keep_indices_]

        return self

    def transform(self, X):
        return X.iloc[:, self.keep_indices_]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_



class OmicsPreprocessor(BaseEstimator, TransformerMixin):

    def __init__(self, k=100):
        self.k = k

    def fit(self, X, y):

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        # 1. Supprimer les profils strictement identiques
        self.duplicate_remover_ = ExactDuplicateRemover()
        X_unique = self.duplicate_remover_.fit_transform(X)

        # 2. Imputation
        self.imputer_ = SimpleImputer(strategy="median")
        X_imp = self.imputer_.fit_transform(X_unique)

        # 3. Suppression des variables constantes
        self.variance_ = VarianceThreshold(threshold=0)
        X_var = self.variance_.fit_transform(X_imp)

        self.variable_names_ = (
            self.duplicate_remover_.get_feature_names_out()[
                self.variance_.get_support()
            ]
        )

        if X_var.shape[1] < self.k:
            raise ValueError(
                f"Seulement {X_var.shape[1]} variables disponibles."
            )

        # 4. Sélection supervisée
        self.selector_ = SelectKBest(
            score_func=f_classif,
            k=self.k
        )

        self.selector_.fit(X_var, y)

        self.selected_features_ = self.variable_names_[
            self.selector_.get_support()
        ]

        return self

    def transform(self, X):

        X_unique = self.duplicate_remover_.transform(X)
        X_imp = self.imputer_.transform(X_unique)
        X_var = self.variance_.transform(X_imp)

        return self.selector_.transform(X_var)

    def get_feature_names_out(self, input_features=None):
        return self.selected_features_
