import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef, f1_score, make_scorer


def mcc_scorer(y_true, y_pred_proba,threshold = 0.3):

    if y_pred_proba.ndim == 1:
        prob_is_som = y_pred_proba
    else:
        if y_pred_proba.shape[1] == 1:
            prob_is_som = np.zeros_like(y_true)
        else:
            prob_is_som = y_pred_proba[:, 1]

    y_pred = (prob_is_som >= threshold).astype(int)

    return matthews_corrcoef(y_true, y_pred)


def f1_scorer(y_true, y_pred_proba, threshold = 0.3):

        if y_pred_proba.ndim == 1:
            prob_is_som = y_pred_proba

        else:     
            prob_is_som = y_pred_proba[:, 1]

        
        y_pred = (prob_is_som >= threshold).astype(int)

        return f1_score(y_true, y_pred)

# ==========================================
# Main function
# ==========================================
def gs_mcc(X_features, som_labels, atom_groups):

    MCC_scorer = make_scorer(
        mcc_scorer,
        response_method="predict_proba"
    )

    rf = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1
    )

    param_grid = {
        "n_estimators": [200,250,300,350,400],
        "max_depth": [None,3],
        "max_features": ["sqrt",None],
        "min_samples_leaf": [1,2],
        "min_samples_split":[2,3,4]
    }

    cv_strategy = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=cv_strategy,
        scoring=MCC_scorer,
        n_jobs=-1,
        verbose=2   # 👈 helpful in script
    )

    grid_search.fit(X_features, som_labels, groups=atom_groups)

    print("Best parameters:", grid_search.best_params_)
    print("Best MCC:", grid_search.best_score_)

    return grid_search


# ==========================================
# Entry point
# ==========================================
if __name__ == "__main__":

    # ❗ Replace these with your actual data loading
    X_features = np.load("X_features.npy")
    som_labels = np.load("som_labels.npy")
    atom_groups = np.load("atom_groups.npy")

    gs_mcc(X_features, som_labels, atom_groups)
