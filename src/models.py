                                                                           
"""Construct deterministic classifiers and feature-importance diagnostics."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from .design import SEED

def models():
    """Return the configured prior, logistic, tree, and random-forest classifiers."""
                                                                               
    return {
        'prior': DummyClassifier(strategy='prior'),
        'logistic': make_pipeline(StandardScaler(), LogisticRegression(
            class_weight='balanced', max_iter=5000, random_state=SEED)),
        'tree': DecisionTreeClassifier(max_depth=4, min_samples_leaf=20,
                                       class_weight='balanced', random_state=SEED),
        'forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                         max_features='sqrt', n_jobs=1,
                                         class_weight='balanced_subsample', random_state=SEED),
    }

def diagnostics(name, fitted, test, labels):
    """Yield model weights or impurity importances with optional permutation-importance statistics."""
                                                                                         
    if name == 'prior':
        return
    is_lr = name == 'logistic'
    # Pipelines expose coefficients through their final estimator; forests use impurity shares.
    weight = fitted[-1].coef_[0] if is_lr else fitted.feature_importances_
    importance = None
    if len(np.unique(labels)) > 1:
        importance = permutation_importance(fitted, test, labels, scoring='average_precision',
                                            n_repeats=10, random_state=SEED, n_jobs=1)
    for i, col in enumerate(test.columns):
        yield dict(model=name, feature=col, weight=weight[i],
                   measure='standardized_log_odds' if is_lr else 'impurity_share',
                   ap_drop=importance.importances_mean[i] if importance else np.nan,
                   shuffle_sd=importance.importances_std[i] if importance else np.nan)
