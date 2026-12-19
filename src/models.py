"""Pipeline builders. Every learned preprocessing step lives inside the pipeline."""
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def column_types(X):
    """Names of numeric and categorical feature columns."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def make_preprocessor(X):
    """Scale numeric columns and one-hot encode categorical ones."""
    numeric, categorical = column_types(X)
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def make_pipeline(X, model, samplers=()):
    """Preprocessing, optional resampling (training data only), then the model."""
    steps = [("preprocess", make_preprocessor(X))]
    steps += [(f"sampler{i}", sampler) for i, sampler in enumerate(samplers)]
    steps.append(("model", model))
    return Pipeline(steps)


def baseline():
    return DummyClassifier(strategy="prior")


def logistic_regression(C=1.0, class_weight=None):
    return LogisticRegression(C=C, class_weight=class_weight, max_iter=2000)


def random_forest():
    return RandomForestClassifier(n_estimators=500, random_state=config.RANDOM_STATE, n_jobs=-1)


def hist_gradient_boosting():
    return HistGradientBoostingClassifier(random_state=config.RANDOM_STATE)
