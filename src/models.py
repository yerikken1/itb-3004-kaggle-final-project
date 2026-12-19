"""Pipeline builders. Every learned preprocessing step lives inside the pipeline."""
from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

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


def smote():
    return SMOTE(random_state=config.RANDOM_STATE, k_neighbors=5)


def random_oversampler():
    return RandomOverSampler(random_state=config.RANDOM_STATE)


def smote_then_undersample():
    """The paper's combination: SMOTE to a 1:2 ratio, then trim the majority to 1:1.5."""
    return (
        SMOTE(sampling_strategy=0.5, random_state=config.RANDOM_STATE, k_neighbors=5),
        RandomUnderSampler(sampling_strategy=2 / 3, random_state=config.RANDOM_STATE),
    )


def make_smotenc_pipeline(X, model):
    """SMOTE-NC: resample while categories are still categories, then one-hot encode."""
    numeric, categorical = column_types(X)
    n_num, n_cat = len(numeric), len(categorical)
    encode = ColumnTransformer(
        [("num", StandardScaler(), numeric), ("cat", OrdinalEncoder(), categorical)]
    )
    sampler = SMOTENC(
        categorical_features=list(range(n_num, n_num + n_cat)),
        random_state=config.RANDOM_STATE,
        k_neighbors=5,
    )
    onehot = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          list(range(n_num, n_num + n_cat)))],
        remainder="passthrough",
    )
    return Pipeline([("encode", encode), ("sampler", sampler), ("onehot", onehot), ("model", model)])
