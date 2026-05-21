# app.py
# IBA Business Datamining Tools - Binary Classification (IBA-BDT.C1)
# Streamlit Cloud 배포용 이진분류 데이터마이닝 교육/분석 도구

from __future__ import annotations

import io
import json
import textwrap
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

APP_TITLE = "IBA Business Datamining Tools - Binary Classification"
APP_TITLE_KR = "IBA 비즈니스 데이터마이닝 도구 - 이진분류"
APP_CODE = "IBA-BDT.C1"
IBA_LAB_HOME = "https://ibalab.pusan.ac.kr/"
IBA_RESEARCH_MATERIALS = "https://ibalab.pusan.ac.kr/ibalab/71427/subview.do"


# =============================================================================
# Page setup
# =============================================================================
st.set_page_config(
    page_title=f"{APP_CODE} | Binary Classification",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
.iba-title {font-size: 2.0rem; font-weight: 800; margin-bottom: 0.1rem;}
.iba-subtitle {font-size: 1.05rem; color: #555; margin-bottom: 1.0rem;}
.process-wrap {display: flex; gap: .35rem; flex-wrap: wrap; margin: .3rem 0 1rem 0;}
.process-step {
    border: 1px solid #D9DEE7;
    border-radius: 999px;
    padding: .35rem .65rem;
    font-size: .82rem;
    background: #F8FAFC;
    color: #334155;
}
.process-step-active {
    border: 2px solid #1F4E79;
    background: #EAF2FB;
    color: #0F3057;
    font-weight: 700;
}
.process-step-done {
    background: #EFF6EF;
    border-color: #9CCB9C;
    color: #246B24;
}
.metric-note {font-size: .84rem; color: #555;}
.small-muted {font-size: .80rem; color: #666;}
.report-box {
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 1rem;
    background: #FFFFFF;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Session state
# =============================================================================
def init_state() -> None:
    defaults = {
        "raw_df": None,
        "data_name": None,
        "target_col": None,
        "positive_label": None,
        "label_mapping": None,
        "X": None,
        "y": None,
        "feature_names": [],
        "preprocess_summary": [],
        "preprocess_config": {},
        "splits": None,
        "split_config": {},
        "selection_method": None,
        "selected_features": [],
        "trained_model": None,
        "trained_model_name": None,
        "trained_model_params": {},
        "selected_model_metrics": None,
        "comparison_metrics": None,
        "comparison_models": None,
        "report_markdown": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# =============================================================================
# Utilities
# =============================================================================
def render_header() -> None:
    st.markdown(f"<div class='iba-title'>{APP_TITLE} ({APP_CODE})</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='iba-subtitle'>{APP_TITLE_KR}</div>", unsafe_allow_html=True)


def render_process_bar(current_step: int) -> None:
    steps = [
        "1 데이터탐색·시각화",
        "2 데이터전처리",
        "3 데이터나누기",
        "4 기법·파라미터 선택",
        "5 변수선정·모형적용",
        "6 성과평가",
        "7 결과·해석·리포트",
    ]
    html = ["<div class='process-wrap'>"]
    for idx, label in enumerate(steps, start=1):
        if idx < current_step:
            cls = "process-step process-step-done"
        elif idx == current_step:
            cls = "process-step process-step-active"
        else:
            cls = "process-step"
        html.append(f"<div class='{cls}'>{label}</div>")
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def sidebar_links() -> None:
    with st.sidebar:
        st.markdown("### IBA Lab Research Materials")
        st.markdown(f"- [IBA Lab Home]({IBA_LAB_HOME})")
        st.markdown(f"- [Research Materials]({IBA_RESEARCH_MATERIALS})")
        st.divider()
        st.caption(
            "Cloud 배포 시 `app.py`와 `requirements.txt`를 같은 저장소에 두고 Streamlit Community Cloud에서 실행하십시오."
        )


def require(condition: bool, message: str) -> bool:
    if not condition:
        st.info(message)
        return False
    return True


def read_csv_file(uploaded_file, encoding: str, sep: str) -> pd.DataFrame:
    if sep == "자동 추정":
        return pd.read_csv(uploaded_file, encoding=encoding, sep=None, engine="python")
    return pd.read_csv(uploaded_file, encoding=encoding, sep=sep)


def get_binary_labels(series: pd.Series) -> List:
    values = series.dropna().unique().tolist()
    if len(values) == 2:
        return values
    return values


def is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)


def safe_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include=[np.number])


def make_downloadable_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=True).encode("utf-8-sig")


def get_feature_matrix_and_target(
    df: pd.DataFrame,
    target_col: str,
    positive_label,
    exclude_cols: List[str],
    numeric_missing: str,
    categorical_missing: str,
    numeric_constant: float,
    categorical_constant: str,
    outlier_method: str,
    iqr_multiplier: float,
    z_threshold: float,
    encode_drop_first: bool,
    scaling_method: str,
    drop_duplicates: bool,
) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict]:
    work = df.copy()
    summary: List[str] = []

    if drop_duplicates:
        before = len(work)
        work = work.drop_duplicates()
        summary.append(f"중복 행 제거: {before - len(work):,}개 제거")

    # target missing removal
    before = len(work)
    work = work.dropna(subset=[target_col])
    if before != len(work):
        summary.append(f"목표변수 결측 행 제거: {before - len(work):,}개 제거")

    y = (work[target_col] == positive_label).astype(int)
    candidate_features = [c for c in work.columns if c != target_col and c not in exclude_cols]
    X_raw = work[candidate_features].copy()

    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_raw.columns if c not in numeric_cols]

    # numeric missing
    if numeric_cols:
        if numeric_missing == "평균 대체":
            X_raw[numeric_cols] = X_raw[numeric_cols].fillna(X_raw[numeric_cols].mean(numeric_only=True))
            summary.append("수치형 결측치: 평균 대체")
        elif numeric_missing == "중앙값 대체":
            X_raw[numeric_cols] = X_raw[numeric_cols].fillna(X_raw[numeric_cols].median(numeric_only=True))
            summary.append("수치형 결측치: 중앙값 대체")
        elif numeric_missing == "상수 대체":
            X_raw[numeric_cols] = X_raw[numeric_cols].fillna(numeric_constant)
            summary.append(f"수치형 결측치: 상수 {numeric_constant} 대체")
        elif numeric_missing == "행 제거":
            before = len(X_raw)
            mask = X_raw[numeric_cols].notna().all(axis=1)
            X_raw = X_raw.loc[mask]
            y = y.loc[mask]
            summary.append(f"수치형 결측치 포함 행 제거: {before - len(X_raw):,}개 제거")

    # categorical missing
    if categorical_cols:
        if categorical_missing == "최빈값 대체":
            for col in categorical_cols:
                mode = X_raw[col].mode(dropna=True)
                fill_value = mode.iloc[0] if len(mode) else categorical_constant
                X_raw[col] = X_raw[col].fillna(fill_value)
            summary.append("범주형 결측치: 최빈값 대체")
        elif categorical_missing == "상수 대체":
            X_raw[categorical_cols] = X_raw[categorical_cols].fillna(categorical_constant)
            summary.append(f"범주형 결측치: 상수 '{categorical_constant}' 대체")
        elif categorical_missing == "행 제거":
            before = len(X_raw)
            mask = X_raw[categorical_cols].notna().all(axis=1)
            X_raw = X_raw.loc[mask]
            y = y.loc[mask]
            summary.append(f"범주형 결측치 포함 행 제거: {before - len(X_raw):,}개 제거")

    # outlier handling before encoding/scaling
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols and outlier_method != "처리 안 함":
        if outlier_method in ["IQR 기준 클리핑", "IQR 기준 행 제거"]:
            q1 = X_raw[numeric_cols].quantile(0.25)
            q3 = X_raw[numeric_cols].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - iqr_multiplier * iqr
            upper = q3 + iqr_multiplier * iqr
            if outlier_method == "IQR 기준 클리핑":
                X_raw[numeric_cols] = X_raw[numeric_cols].clip(lower=lower, upper=upper, axis=1)
                summary.append(f"이상치 처리: IQR {iqr_multiplier}배 기준 클리핑")
            else:
                before = len(X_raw)
                mask = ~((X_raw[numeric_cols] < lower) | (X_raw[numeric_cols] > upper)).any(axis=1)
                X_raw = X_raw.loc[mask]
                y = y.loc[mask]
                summary.append(f"이상치 처리: IQR 기준 행 제거 {before - len(X_raw):,}개")
        elif outlier_method == "Z-score 기준 행 제거":
            before = len(X_raw)
            z = np.abs(stats.zscore(X_raw[numeric_cols], nan_policy="omit"))
            z_df = pd.DataFrame(z, columns=numeric_cols, index=X_raw.index).replace([np.inf, -np.inf], np.nan).fillna(0)
            mask = (z_df <= z_threshold).all(axis=1)
            X_raw = X_raw.loc[mask]
            y = y.loc[mask]
            summary.append(f"이상치 처리: Z-score>{z_threshold} 행 제거 {before - len(X_raw):,}개")

    # one-hot encoding
    categorical_cols = X_raw.select_dtypes(exclude=[np.number]).columns.tolist()
    if categorical_cols:
        X_encoded = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=encode_drop_first, dummy_na=False)
        summary.append(f"범주형 변수 인코딩: One-Hot Encoding, 대상 {len(categorical_cols):,}개")
    else:
        X_encoded = X_raw.copy()
        summary.append("범주형 변수 인코딩: 대상 없음")

    X_encoded = X_encoded.apply(pd.to_numeric, errors="coerce")
    if X_encoded.isna().sum().sum() > 0:
        X_encoded = X_encoded.fillna(0)
        summary.append("인코딩 이후 잔여 결측값: 0으로 대체")

    # scaling
    if scaling_method != "적용 안 함":
        scaler = StandardScaler() if scaling_method == "표준화(StandardScaler)" else MinMaxScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X_encoded),
            columns=X_encoded.columns,
            index=X_encoded.index,
        )
        X_encoded = X_scaled
        summary.append(f"스케일링: {scaling_method}")
    else:
        summary.append("스케일링: 적용 안 함")

    X_encoded.columns = X_encoded.columns.astype(str)
    y = y.loc[X_encoded.index]

    config = {
        "exclude_cols": exclude_cols,
        "numeric_missing": numeric_missing,
        "categorical_missing": categorical_missing,
        "outlier_method": outlier_method,
        "scaling_method": scaling_method,
        "encode_drop_first": encode_drop_first,
        "summary": summary,
    }
    return X_encoded, y.astype(int), summary, config


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    train_ratio: float,
    valid_ratio: float,
    test_ratio: float,
    random_state: int,
    stratify: bool,
) -> Dict[str, pd.DataFrame | pd.Series]:
    strat = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=strat,
    )

    if valid_ratio > 0:
        valid_adjusted = valid_ratio / (train_ratio + valid_ratio)
        strat_temp = y_temp if stratify else None
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_temp,
            y_temp,
            test_size=valid_adjusted,
            random_state=random_state,
            stratify=strat_temp,
        )
    else:
        X_train, y_train = X_temp, y_temp
        X_valid = pd.DataFrame(columns=X.columns)
        y_valid = pd.Series(dtype=int)

    return {
        "X_train": X_train,
        "X_valid": X_valid,
        "X_test": X_test,
        "y_train": y_train,
        "y_valid": y_valid,
        "y_test": y_test,
    }


def ttest_feature_selection(X_train: pd.DataFrame, y_train: pd.Series, alpha: float) -> pd.DataFrame:
    rows = []
    y_train = y_train.loc[X_train.index]
    for col in X_train.columns:
        group0 = X_train.loc[y_train == 0, col].dropna()
        group1 = X_train.loc[y_train == 1, col].dropna()
        if group0.nunique() <= 1 and group1.nunique() <= 1:
            t_stat, p_val = np.nan, 1.0
        else:
            t_stat, p_val = stats.ttest_ind(group0, group1, equal_var=False, nan_policy="omit")
        rows.append({"feature": col, "t_stat": t_stat, "p_value": p_val})
    result = pd.DataFrame(rows).sort_values("p_value", na_position="last")
    result["selected"] = result["p_value"] < alpha
    return result


def rank_features_for_stepwise(X_train: pd.DataFrame, y_train: pd.Series, max_features: int) -> List[str]:
    t_df = ttest_feature_selection(X_train, y_train, alpha=1.0)
    ranked = t_df.sort_values("p_value", na_position="last")["feature"].tolist()
    return ranked[: min(max_features, len(ranked))]


def logit_aic(X: pd.DataFrame, y: pd.Series) -> float:
    try:
        X_const = sm.add_constant(X, has_constant="add")
        model = sm.Logit(y, X_const).fit(disp=False, maxiter=150)
        return float(model.aic)
    except Exception:
        return np.inf


def stepwise_forward_aic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidates: List[str],
    max_steps: int,
    min_delta: float = 1e-4,
) -> List[str]:
    selected: List[str] = []
    remaining = candidates.copy()
    current_aic = logit_aic(pd.DataFrame(index=X_train.index), y_train)

    for _ in range(max_steps):
        scores = []
        for feature in remaining:
            trial = selected + [feature]
            aic = logit_aic(X_train[trial], y_train)
            scores.append((aic, feature))
        if not scores:
            break
        best_aic, best_feature = min(scores, key=lambda x: x[0])
        if best_aic + min_delta < current_aic:
            selected.append(best_feature)
            remaining.remove(best_feature)
            current_aic = best_aic
        else:
            break
    return selected


def stepwise_backward_aic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidates: List[str],
    min_delta: float = 1e-4,
) -> List[str]:
    selected = candidates.copy()
    current_aic = logit_aic(X_train[selected], y_train) if selected else np.inf

    improved = True
    while improved and len(selected) > 1:
        improved = False
        scores = []
        for feature in selected:
            trial = [f for f in selected if f != feature]
            aic = logit_aic(X_train[trial], y_train)
            scores.append((aic, feature))
        best_aic, remove_feature = min(scores, key=lambda x: x[0])
        if best_aic + min_delta < current_aic:
            selected.remove(remove_feature)
            current_aic = best_aic
            improved = True
    return selected


def parse_hidden_layers(text: str) -> Tuple[int, ...]:
    try:
        values = tuple(int(x.strip()) for x in text.split(",") if x.strip())
        return values if values else (64, 32)
    except Exception:
        return (64, 32)


def build_model(model_name: str, params: Dict):
    if model_name == "Logit":
        penalty = params.get("penalty", "l2")
        solver = "lbfgs"
        l1_ratio = None
        if penalty in ["l1", "elasticnet"]:
            solver = "saga"
        if penalty == "elasticnet":
            l1_ratio = params.get("l1_ratio", 0.5)
        return LogisticRegression(
            C=params.get("C", 1.0),
            penalty=penalty,
            solver=solver,
            l1_ratio=l1_ratio,
            max_iter=params.get("max_iter", 1000),
            class_weight=params.get("class_weight", None),
            random_state=params.get("random_state", 42),
        )

    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            class_weight=params.get("class_weight", None),
            random_state=params.get("random_state", 42),
            n_jobs=-1,
        )

    if model_name == "SVM":
        return SVC(
            C=params.get("C", 1.0),
            kernel=params.get("kernel", "rbf"),
            gamma=params.get("gamma", "scale"),
            degree=params.get("degree", 3),
            probability=True,
            class_weight=params.get("class_weight", None),
            random_state=params.get("random_state", 42),
        )

    if model_name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=params.get("hidden_layer_sizes", (64, 32)),
            activation=params.get("activation", "relu"),
            alpha=params.get("alpha", 0.0001),
            learning_rate_init=params.get("learning_rate_init", 0.001),
            max_iter=params.get("max_iter", 300),
            random_state=params.get("random_state", 42),
            early_stopping=params.get("early_stopping", True),
        )
    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        raw_min, raw_max = np.min(raw), np.max(raw)
        if raw_max == raw_min:
            return np.full_like(raw, 0.5, dtype=float)
        return (raw - raw_min) / (raw_max - raw_min)
    pred = model.predict(X)
    return np.asarray(pred, dtype=float)


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> Dict:
    y_score = predict_scores(model, X)
    y_pred = (y_score >= threshold).astype(int)
    try:
        auc = roc_auc_score(y, y_score)
    except Exception:
        auc = np.nan
    return {
        "AUC_ROC": auc,
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1_Score": f1_score(y, y_pred, zero_division=0),
        "Confusion_Matrix": confusion_matrix(y, y_pred),
        "y_score": y_score,
        "y_pred": y_pred,
    }


def metrics_to_frame(metrics_dict: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for split_name, m in metrics_dict.items():
        rows.append(
            {
                "Dataset": split_name,
                "AUC-ROC": m.get("AUC_ROC", np.nan),
                "Accuracy": m.get("Accuracy", np.nan),
                "Precision": m.get("Precision", np.nan),
                "Recall": m.get("Recall", np.nan),
                "F1-Score": m.get("F1_Score", np.nan),
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(cm: np.ndarray, labels: List[str]) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred {labels[0]}", f"Pred {labels[1]}"],
            y=[f"Actual {labels[0]}", f"Actual {labels[1]}"],
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), title="Confusion Classification Matrix")
    return fig


def plot_roc_curve(y_true: pd.Series, y_score: np.ndarray, title: str) -> go.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={auc:.4f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def default_model_params(random_state: int = 42) -> Dict[str, Dict]:
    return {
        "Logit": {"C": 1.0, "penalty": "l2", "max_iter": 1000, "class_weight": None, "random_state": random_state},
        "Random Forest": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": None,
            "random_state": random_state,
        },
        "SVM": {"C": 1.0, "kernel": "rbf", "gamma": "scale", "degree": 3, "class_weight": None, "random_state": random_state},
        "MLP": {
            "hidden_layer_sizes": (64, 32),
            "activation": "relu",
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
            "max_iter": 300,
            "early_stopping": True,
            "random_state": random_state,
        },
    }


def compare_models(
    splits: Dict,
    features: List[str],
    selected_model_name: str,
    selected_model,
    selected_params: Dict,
    threshold: float,
    random_state: int,
) -> Tuple[pd.DataFrame, Dict]:
    model_params = default_model_params(random_state=random_state)
    model_params[selected_model_name] = selected_params

    rows = []
    fitted_models = {}
    for model_name, params in model_params.items():
        try:
            if model_name == selected_model_name and selected_model is not None:
                model = selected_model
            else:
                model = build_model(model_name, params)
                model.fit(splits["X_train"][features], splits["y_train"])
            fitted_models[model_name] = model

            valid_metrics = None
            if len(splits["y_valid"]) > 0:
                valid_metrics = evaluate_model(model, splits["X_valid"][features], splits["y_valid"], threshold)
            test_metrics = evaluate_model(model, splits["X_test"][features], splits["y_test"], threshold)

            row = {"Model": model_name}
            if valid_metrics:
                row.update(
                    {
                        "Valid AUC-ROC": valid_metrics["AUC_ROC"],
                        "Valid Accuracy": valid_metrics["Accuracy"],
                        "Valid Precision": valid_metrics["Precision"],
                        "Valid Recall": valid_metrics["Recall"],
                        "Valid F1-Score": valid_metrics["F1_Score"],
                    }
                )
            row.update(
                {
                    "Test AUC-ROC": test_metrics["AUC_ROC"],
                    "Test Accuracy": test_metrics["Accuracy"],
                    "Test Precision": test_metrics["Precision"],
                    "Test Recall": test_metrics["Recall"],
                    "Test F1-Score": test_metrics["F1_Score"],
                }
            )
            rows.append(row)
        except Exception as exc:
            rows.append({"Model": model_name, "Error": str(exc)})

    result = pd.DataFrame(rows)
    if "Test AUC-ROC" in result.columns:
        result = result.sort_values("Test AUC-ROC", ascending=False, na_position="last")
    return result, fitted_models


def make_feature_importance(model_name: str, model, features: List[str]) -> pd.DataFrame:
    if model_name == "Logit" and hasattr(model, "coef_"):
        coef = model.coef_[0]
        out = pd.DataFrame({"feature": features, "coefficient": coef})
        out["odds_ratio"] = np.exp(out["coefficient"])
        out["direction"] = np.where(out["coefficient"] >= 0, "정의 영향", "부의 영향")
        return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index)

    if model_name == "Random Forest" and hasattr(model, "feature_importances_"):
        out = pd.DataFrame({"feature": features, "importance": model.feature_importances_})
        return out.sort_values("importance", ascending=False)

    if model_name == "SVM" and getattr(model, "kernel", None) == "linear" and hasattr(model, "coef_"):
        coef = model.coef_[0]
        out = pd.DataFrame({"feature": features, "coefficient": coef})
        out["direction"] = np.where(out["coefficient"] >= 0, "정의 영향", "부의 영향")
        return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index)

    return pd.DataFrame()


def generate_report(
    project_title: str,
    analyst_name: str,
    threshold: float,
    interpretation_note: str,
) -> str:
    data_name = st.session_state.get("data_name") or "사용자 업로드 데이터"
    df = st.session_state.get("raw_df")
    X = st.session_state.get("X")
    y = st.session_state.get("y")
    splits = st.session_state.get("splits")
    selected_features = st.session_state.get("selected_features") or []
    model_name = st.session_state.get("trained_model_name")
    params = st.session_state.get("trained_model_params") or {}
    metrics = st.session_state.get("selected_model_metrics") or {}
    comparison = st.session_state.get("comparison_metrics")
    preprocess_summary = st.session_state.get("preprocess_summary") or []
    split_config = st.session_state.get("split_config") or {}
    label_mapping = st.session_state.get("label_mapping") or {}

    metrics_df = metrics_to_frame(metrics) if metrics else pd.DataFrame()

    model = st.session_state.get("trained_model")
    imp_df = make_feature_importance(model_name, model, selected_features) if model is not None else pd.DataFrame()
    top_features_md = "해당 모델에서는 기본 중요도/계수 해석을 자동 산출하지 않았습니다."
    if not imp_df.empty:
        top_features_md = imp_df.head(15).to_markdown(index=False)

    comparison_md = "모델 비교를 아직 실행하지 않았습니다."
    if isinstance(comparison, pd.DataFrame) and not comparison.empty:
        comparison_md = comparison.to_markdown(index=False)

    metrics_md = "성과 평가 결과가 없습니다."
    if not metrics_df.empty:
        metrics_md = metrics_df.to_markdown(index=False)

    split_rows = []
    if splits:
        split_rows = [
            ["Train", len(splits["y_train"]), float(splits["y_train"].mean())],
            ["Validation", len(splits["y_valid"]), float(splits["y_valid"].mean()) if len(splits["y_valid"]) else np.nan],
            ["Test", len(splits["y_test"]), float(splits["y_test"].mean())],
        ]
    split_md = pd.DataFrame(split_rows, columns=["Dataset", "N", "Positive rate"]).to_markdown(index=False) if split_rows else "데이터 분할 정보 없음"

    report = f"""
# {project_title}

## 1. 분석 개요

- 도구명: {APP_TITLE} ({APP_CODE})
- 분석자: {analyst_name or '-'}
- 생성일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 데이터명: {data_name}
- 분석유형: Binary Classification
- 목표변수: {st.session_state.get('target_col')}
- 양성 클래스(1): {st.session_state.get('positive_label')}
- 클래스 매핑: `{json.dumps(label_mapping, ensure_ascii=False)}`

## 2. 데이터 개요

- 원자료 크기: {df.shape[0]:,}행 × {df.shape[1]:,}열
- 전처리 후 입력 데이터 크기: {X.shape[0]:,}행 × {X.shape[1]:,}열
- 전처리 후 양성 클래스 비율: {float(y.mean()):.4f}

## 3. 전처리 과정

{chr(10).join([f'- {item}' for item in preprocess_summary]) if preprocess_summary else '- 전처리 정보 없음'}

## 4. 데이터 분할

- 설정 비율: Train {split_config.get('train_ratio', '-')}, Validation {split_config.get('valid_ratio', '-')}, Test {split_config.get('test_ratio', '-')}
- 난수시드: {split_config.get('random_state', '-')}
- 층화분할 사용: {split_config.get('stratify', '-')}

{split_md}

## 5. 변수 선정 및 데이터마이닝 기법

- 변수 선정 방법: {st.session_state.get('selection_method')}
- 선택 변수 수: {len(selected_features):,}
- 선택 변수 목록: {', '.join(selected_features[:80])}{' ...' if len(selected_features) > 80 else ''}
- 적용 모형: {model_name}
- 모형 파라미터: `{json.dumps(params, ensure_ascii=False, default=str)}`

## 6. 모형 성과 평가

- 분류 임계값: {threshold:.3f}

{metrics_md}

## 7. 타 모형 비교

동일한 선택 변수 집합을 사용하여 비교하였습니다.

{comparison_md}

## 8. 주요 변수 해석

{top_features_md}

## 9. 결과 및 해석

{interpretation_note.strip() if interpretation_note.strip() else '사용자 해석 메모가 입력되지 않았습니다.'}

### 해석 기준

- Logit 계수가 양수이면 양성 클래스에 대한 정의 영향을 의미합니다.
- Logit 계수가 음수이면 양성 클래스에 대한 부의 영향을 의미합니다.
- Random Forest의 중요도는 예측 기여도의 상대적 크기이며, 방향성은 직접 의미하지 않습니다.
- SVM RBF 및 MLP는 본 코드에서 기본적으로 방향성 해석을 자동 산출하지 않습니다.
"""
    return textwrap.dedent(report).strip()


def render_dataframe_with_download(df: pd.DataFrame, label: str, file_name: str) -> None:
    st.dataframe(df, use_container_width=True)
    st.download_button(
        label=f"{label} CSV 다운로드",
        data=make_downloadable_csv(df),
        file_name=file_name,
        mime="text/csv",
    )


# =============================================================================
# UI
# =============================================================================
render_header()
sidebar_links()

with st.sidebar:
    st.markdown("### 전체 절차")
    st.caption("각 탭을 순서대로 진행하십시오. 이전 단계 결과는 Session State에 저장됩니다.")
    if st.button("전체 상태 초기화", type="secondary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        init_state()
        st.rerun()


tabs = st.tabs(
    [
        "① 탐색·시각화",
        "② 전처리",
        "③ 데이터 나누기",
        "④ 기법·파라미터",
        "⑤ 변수선정·모형적용",
        "⑥ 성과평가",
        "⑦ 결과·해석",
    ]
)


# =============================================================================
# Tab 1: Data exploration & visualization
# =============================================================================
with tabs[0]:
    render_process_bar(1)
    st.subheader("1. 데이터탐색 및 시각화")

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        uploaded_file = st.file_uploader("CSV 데이터 파일 업로드", type=["csv"])
    with c2:
        encoding = st.selectbox("인코딩", ["utf-8", "utf-8-sig", "cp949", "euc-kr", "latin1"], index=0)
    with c3:
        sep = st.selectbox("구분자", ["자동 추정", ",", ";", "\t", "|"], index=0)

    if uploaded_file is not None:
        try:
            df = read_csv_file(uploaded_file, encoding, sep)
            st.session_state.raw_df = df
            st.session_state.data_name = uploaded_file.name
            st.success(f"데이터 불러오기 완료: {df.shape[0]:,}행 × {df.shape[1]:,}열")
        except Exception as exc:
            st.error(f"CSV 파일을 읽는 중 오류가 발생했습니다: {exc}")

    df = st.session_state.raw_df
    if df is not None:
        st.markdown("#### 데이터 기본 정보")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("행 수", f"{df.shape[0]:,}")
        c2.metric("열 수", f"{df.shape[1]:,}")
        c3.metric("결측값 수", f"{int(df.isna().sum().sum()):,}")
        c4.metric("중복 행 수", f"{int(df.duplicated().sum()):,}")

        with st.expander("데이터 미리보기", expanded=True):
            st.dataframe(df.head(100), use_container_width=True)

        target_candidates = df.columns.tolist()
        target_index = target_candidates.index(st.session_state.target_col) if st.session_state.target_col in target_candidates else 0
        target_col = st.selectbox("목표변수 선택: 반드시 이진분류 대상이어야 함", target_candidates, index=target_index)
        unique_values = get_binary_labels(df[target_col])

        if len(unique_values) != 2:
            st.warning(f"선택한 목표변수의 고유값 수가 {len(unique_values):,}개입니다. 이 도구는 이진분류만 지원합니다.")
        else:
            pos_index = 1 if len(unique_values) > 1 else 0
            if st.session_state.positive_label in unique_values:
                pos_index = unique_values.index(st.session_state.positive_label)
            positive_label = st.selectbox("양성 클래스(1)로 사용할 값", unique_values, index=pos_index)
            st.session_state.target_col = target_col
            st.session_state.positive_label = positive_label
            st.session_state.label_mapping = {"0": str([v for v in unique_values if v != positive_label][0]), "1": str(positive_label)}

            target_counts = df[target_col].value_counts(dropna=False).reset_index()
            target_counts.columns = [target_col, "count"]
            fig = px.bar(target_counts, x=target_col, y="count", title="목표변수 클래스 분포")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### 기술통계분석")
        desc_option = st.radio("기술통계 범위", ["전체", "수치형", "범주형"], horizontal=True)
        if desc_option == "전체":
            desc_df = df.describe(include="all").T
        elif desc_option == "수치형":
            desc_df = df.describe(include=[np.number]).T
        else:
            desc_df = df.describe(exclude=[np.number]).T
        st.dataframe(desc_df, use_container_width=True)

        missing_df = pd.DataFrame(
            {
                "missing_count": df.isna().sum(),
                "missing_rate": df.isna().mean(),
                "dtype": df.dtypes.astype(str),
            }
        ).sort_values("missing_rate", ascending=False)
        with st.expander("결측치 요약"):
            st.dataframe(missing_df, use_container_width=True)

        st.markdown("#### 데이터 시각화")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in df.columns if c not in numeric_cols]

        v1, v2 = st.columns(2)
        with v1:
            if numeric_cols:
                hist_col = st.selectbox("히스토그램 변수", numeric_cols)
                color_col = st.session_state.target_col if st.session_state.target_col in df.columns else None
                fig = px.histogram(df, x=hist_col, color=color_col, marginal="box", title=f"{hist_col} 분포")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("수치형 변수가 없습니다.")

        with v2:
            if categorical_cols:
                bar_col = st.selectbox("범주형 막대그래프 변수", categorical_cols)
                count_df = df[bar_col].astype(str).value_counts().head(30).reset_index()
                count_df.columns = [bar_col, "count"]
                fig = px.bar(count_df, x=bar_col, y="count", title=f"{bar_col} 빈도 상위 30개")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("범주형 변수가 없습니다.")

        if len(numeric_cols) >= 2:
            with st.expander("상관관계 Heatmap", expanded=False):
                corr_cols = st.multiselect("상관관계 분석 변수", numeric_cols, default=numeric_cols[: min(12, len(numeric_cols))])
                if len(corr_cols) >= 2:
                    corr = df[corr_cols].corr(numeric_only=True)
                    fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap")
                    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Tab 2: Data preprocessing
# =============================================================================
with tabs[1]:
    render_process_bar(2)
    st.subheader("2. 데이터전처리: 결측치, 이상치, 표준화")

    df = st.session_state.raw_df
    if require(df is not None, "먼저 ① 탐색·시각화 탭에서 CSV 데이터를 업로드하십시오."):
        if require(st.session_state.target_col is not None, "① 탭에서 이진 목표변수와 양성 클래스를 선택하십시오."):
            st.markdown("#### 전처리 설정")
            all_cols = df.columns.tolist()
            target_col = st.session_state.target_col
            default_exclude = [c for c in all_cols if c.lower() in ["id", "index", "no", "번호"]]
            exclude_cols = st.multiselect(
                "입력변수에서 제외할 열",
                [c for c in all_cols if c != target_col],
                default=[c for c in default_exclude if c != target_col],
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                drop_duplicates = st.checkbox("중복 행 제거", value=True)
                numeric_missing = st.selectbox("수치형 결측치 처리", ["중앙값 대체", "평균 대체", "상수 대체", "행 제거"], index=0)
                numeric_constant = st.number_input("수치형 상수 대체값", value=0.0)
            with c2:
                categorical_missing = st.selectbox("범주형 결측치 처리", ["최빈값 대체", "상수 대체", "행 제거"], index=0)
                categorical_constant = st.text_input("범주형 상수 대체값", value="Missing")
                encode_drop_first = st.checkbox("One-Hot Encoding에서 첫 범주 제거(drop_first)", value=True)
            with c3:
                outlier_method = st.selectbox("이상치 처리", ["처리 안 함", "IQR 기준 클리핑", "IQR 기준 행 제거", "Z-score 기준 행 제거"], index=0)
                iqr_multiplier = st.number_input("IQR 배수", min_value=0.5, max_value=5.0, value=1.5, step=0.1)
                z_threshold = st.number_input("Z-score 임계값", min_value=1.0, max_value=10.0, value=3.0, step=0.1)

            scaling_method = st.radio(
                "표준화/정규화",
                ["적용 안 함", "표준화(StandardScaler)", "정규화(MinMaxScaler)"],
                horizontal=True,
                index=1,
            )

            if st.button("전처리 실행", type="primary"):
                try:
                    X, y, summary, config = get_feature_matrix_and_target(
                        df=df,
                        target_col=target_col,
                        positive_label=st.session_state.positive_label,
                        exclude_cols=exclude_cols,
                        numeric_missing=numeric_missing,
                        categorical_missing=categorical_missing,
                        numeric_constant=numeric_constant,
                        categorical_constant=categorical_constant,
                        outlier_method=outlier_method,
                        iqr_multiplier=iqr_multiplier,
                        z_threshold=z_threshold,
                        encode_drop_first=encode_drop_first,
                        scaling_method=scaling_method,
                        drop_duplicates=drop_duplicates,
                    )
                    if y.nunique() != 2:
                        st.error("전처리 이후 목표변수 클래스가 2개가 아닙니다. 행 제거 조건을 완화하십시오.")
                    elif X.shape[1] == 0:
                        st.error("전처리 이후 입력변수가 없습니다. 제외 열 설정을 확인하십시오.")
                    else:
                        st.session_state.X = X
                        st.session_state.y = y
                        st.session_state.feature_names = X.columns.tolist()
                        st.session_state.preprocess_summary = summary
                        st.session_state.preprocess_config = config
                        # Downstream reset
                        st.session_state.splits = None
                        st.session_state.selected_features = []
                        st.session_state.trained_model = None
                        st.success(f"전처리 완료: {X.shape[0]:,}행 × {X.shape[1]:,}개 입력변수")
                except Exception as exc:
                    st.error(f"전처리 중 오류가 발생했습니다: {exc}")

            if st.session_state.X is not None:
                st.markdown("#### 전처리 결과")
                c1, c2, c3 = st.columns(3)
                c1.metric("분석 행 수", f"{st.session_state.X.shape[0]:,}")
                c2.metric("입력변수 수", f"{st.session_state.X.shape[1]:,}")
                c3.metric("양성 클래스 비율", f"{st.session_state.y.mean():.4f}")

                with st.expander("전처리 요약", expanded=True):
                    for item in st.session_state.preprocess_summary:
                        st.write(f"- {item}")

                with st.expander("전처리 데이터 미리보기"):
                    preview = st.session_state.X.head(100).copy()
                    preview["__target__"] = st.session_state.y.head(100).values
                    st.dataframe(preview, use_container_width=True)

                st.download_button(
                    "전처리 데이터 CSV 다운로드",
                    data=pd.concat([st.session_state.X, st.session_state.y.rename("target_binary")], axis=1).to_csv(index=False).encode("utf-8-sig"),
                    file_name="iba_bdt_c1_preprocessed.csv",
                    mime="text/csv",
                )


# =============================================================================
# Tab 3: Data partitioning
# =============================================================================
with tabs[2]:
    render_process_bar(3)
    st.subheader("3. 데이터나누기: Train / Validation / Test")

    if require(st.session_state.X is not None, "먼저 ② 전처리 탭에서 전처리를 실행하십시오."):
        X = st.session_state.X
        y = st.session_state.y

        st.markdown("#### 분할 비율 설정")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            train_pct = st.number_input("Train 비율(%)", min_value=10, max_value=90, value=60, step=5)
        with c2:
            valid_pct = st.number_input("Validation 비율(%)", min_value=0, max_value=60, value=20, step=5)
        with c3:
            test_pct = st.number_input("Test 비율(%)", min_value=10, max_value=60, value=20, step=5)
        with c4:
            random_state = st.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)

        stratify = st.checkbox("목표변수 비율을 유지하는 층화분할 사용", value=True)
        total_pct = train_pct + valid_pct + test_pct
        if total_pct != 100:
            st.warning(f"현재 합계는 {total_pct}%입니다. 합계가 100%가 되어야 분할할 수 있습니다.")

        if st.button("데이터 분할 실행", type="primary", disabled=(total_pct != 100)):
            try:
                splits = split_data(
                    X=X,
                    y=y,
                    train_ratio=train_pct / 100,
                    valid_ratio=valid_pct / 100,
                    test_ratio=test_pct / 100,
                    random_state=int(random_state),
                    stratify=stratify,
                )
                st.session_state.splits = splits
                st.session_state.split_config = {
                    "train_ratio": f"{train_pct}%",
                    "valid_ratio": f"{valid_pct}%",
                    "test_ratio": f"{test_pct}%",
                    "random_state": int(random_state),
                    "stratify": stratify,
                }
                st.session_state.trained_model = None
                st.success("데이터 분할 완료")
            except Exception as exc:
                st.error(f"데이터 분할 중 오류가 발생했습니다: {exc}")

        if st.session_state.splits is not None:
            splits = st.session_state.splits
            split_summary = pd.DataFrame(
                [
                    ["Train", len(splits["y_train"]), splits["X_train"].shape[1], float(splits["y_train"].mean())],
                    ["Validation", len(splits["y_valid"]), splits["X_valid"].shape[1], float(splits["y_valid"].mean()) if len(splits["y_valid"]) else np.nan],
                    ["Test", len(splits["y_test"]), splits["X_test"].shape[1], float(splits["y_test"].mean())],
                ],
                columns=["Dataset", "N", "Features", "Positive Rate"],
            )
            render_dataframe_with_download(split_summary, "분할 요약", "iba_bdt_c1_split_summary.csv")


# =============================================================================
# Tab 4: Model and parameter selection
# =============================================================================
with tabs[3]:
    render_process_bar(4)
    st.subheader("4. 데이터마이닝 기법 선택 및 파라미터 조절")

    if require(st.session_state.splits is not None, "먼저 ③ 데이터 나누기 탭에서 Train/Validation/Test를 생성하십시오."):
        model_name = st.selectbox("데이터마이닝 기법 선택", ["Logit", "Random Forest", "SVM", "MLP"])
        class_weight_option = st.selectbox("Class Weight", ["None", "balanced"], index=0)
        class_weight = None if class_weight_option == "None" else "balanced"
        random_state = st.session_state.split_config.get("random_state", 42)

        params: Dict = {"class_weight": class_weight, "random_state": random_state}

        st.markdown("#### 파라미터")
        if model_name == "Logit":
            c1, c2, c3 = st.columns(3)
            with c1:
                params["C"] = st.number_input("C: 규제 강도 역수", min_value=0.001, max_value=1000.0, value=1.0, step=0.1)
            with c2:
                params["penalty"] = st.selectbox("Penalty", ["l2", "l1", "elasticnet"], index=0)
            with c3:
                params["max_iter"] = st.number_input("Max Iterations", min_value=100, max_value=10000, value=1000, step=100)
            if params["penalty"] == "elasticnet":
                params["l1_ratio"] = st.slider("ElasticNet L1 ratio", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

        elif model_name == "Random Forest":
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                params["n_estimators"] = st.number_input("n_estimators", min_value=50, max_value=2000, value=300, step=50)
            with c2:
                max_depth_raw = st.number_input("max_depth: 0이면 제한 없음", min_value=0, max_value=100, value=0, step=1)
                params["max_depth"] = None if max_depth_raw == 0 else int(max_depth_raw)
            with c3:
                params["min_samples_split"] = st.number_input("min_samples_split", min_value=2, max_value=50, value=2, step=1)
            with c4:
                params["min_samples_leaf"] = st.number_input("min_samples_leaf", min_value=1, max_value=50, value=1, step=1)

        elif model_name == "SVM":
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                params["C"] = st.number_input("C", min_value=0.001, max_value=1000.0, value=1.0, step=0.1)
            with c2:
                params["kernel"] = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"], index=0)
            with c3:
                params["gamma"] = st.selectbox("Gamma", ["scale", "auto"], index=0)
            with c4:
                params["degree"] = st.number_input("Degree(poly kernel)", min_value=2, max_value=10, value=3, step=1)

        elif model_name == "MLP":
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                hidden_text = st.text_input("Hidden layers 예: 64,32", value="64,32")
                params["hidden_layer_sizes"] = parse_hidden_layers(hidden_text)
            with c2:
                params["activation"] = st.selectbox("Activation", ["relu", "tanh", "logistic"], index=0)
            with c3:
                params["alpha"] = st.number_input("Alpha(L2)", min_value=0.0, max_value=1.0, value=0.0001, format="%.5f")
            with c4:
                params["learning_rate_init"] = st.number_input("Learning rate", min_value=0.00001, max_value=1.0, value=0.001, format="%.5f")
            params["max_iter"] = st.number_input("Max Iterations", min_value=100, max_value=3000, value=300, step=100)
            params["early_stopping"] = st.checkbox("Early stopping", value=True)

        st.session_state.trained_model_name = model_name
        st.session_state.trained_model_params = params
        st.success("기법 및 파라미터 설정이 저장되었습니다. 다음 탭에서 변수 선정 및 모형 학습을 실행하십시오.")
        st.json({"model": model_name, "params": params})


# =============================================================================
# Tab 5: Feature selection and model application
# =============================================================================
with tabs[4]:
    render_process_bar(5)
    st.subheader("5. 데이터마이닝 기법 적용: 변수 선정 및 모형 학습")

    if require(st.session_state.splits is not None, "먼저 ③ 데이터 나누기 탭을 완료하십시오."):
        splits = st.session_state.splits
        features_all = splits["X_train"].columns.tolist()

        model_name = st.session_state.trained_model_name or "Logit"
        params = st.session_state.trained_model_params or default_model_params().get(model_name, {})
        st.markdown(f"#### 현재 선택 기법: `{model_name}`")

        selection_method = st.selectbox(
            "변수 선정 방법",
            [
                "사람이 직접 선택",
                "T-test p<0.05",
                "T-test p<0.01",
                "Stepwise Forward(AIC-Logit)",
                "Stepwise Backward(AIC-Logit)",
                "전체 변수 사용",
            ],
            index=0,
        )

        selected_features: List[str] = []
        selection_detail_df: Optional[pd.DataFrame] = None

        if selection_method == "사람이 직접 선택":
            default_manual = features_all[: min(30, len(features_all))]
            selected_features = st.multiselect("Train Data 기준 사용할 입력변수 선택", features_all, default=default_manual)

        elif selection_method in ["T-test p<0.05", "T-test p<0.01"]:
            alpha = 0.05 if selection_method.endswith("0.05") else 0.01
            selection_detail_df = ttest_feature_selection(splits["X_train"], splits["y_train"], alpha=alpha)
            selected_features = selection_detail_df.loc[selection_detail_df["selected"], "feature"].tolist()
            st.write(f"선택 변수 수: {len(selected_features):,}개 / 전체 {len(features_all):,}개")
            with st.expander("T-test 결과표"):
                st.dataframe(selection_detail_df, use_container_width=True)

        elif selection_method in ["Stepwise Forward(AIC-Logit)", "Stepwise Backward(AIC-Logit)"]:
            c1, c2 = st.columns(2)
            with c1:
                max_candidates = st.number_input("Stepwise 후보 변수 최대 수", min_value=5, max_value=min(200, len(features_all)), value=min(30, len(features_all)), step=5)
            with c2:
                max_steps = st.number_input("Forward 최대 선택 단계", min_value=1, max_value=min(100, len(features_all)), value=min(20, len(features_all)), step=1)
            st.caption("Stepwise는 Train Data에서만 수행합니다. 후보가 많으면 계산 시간이 크게 증가하므로 T-test p-value 기준으로 후보를 선별합니다.")
            if st.button("Stepwise 변수 선정 실행", type="secondary"):
                with st.spinner("Stepwise 변수 선정 중..."):
                    candidates = rank_features_for_stepwise(splits["X_train"], splits["y_train"], int(max_candidates))
                    if selection_method == "Stepwise Forward(AIC-Logit)":
                        selected_features = stepwise_forward_aic(
                            splits["X_train"], splits["y_train"], candidates, max_steps=int(max_steps)
                        )
                    else:
                        selected_features = stepwise_backward_aic(splits["X_train"], splits["y_train"], candidates)
                    st.session_state.selected_features = selected_features
                    st.session_state.selection_method = selection_method
                st.success(f"Stepwise 변수 선정 완료: {len(selected_features):,}개")
            else:
                selected_features = st.session_state.selected_features if st.session_state.selection_method == selection_method else []

        elif selection_method == "전체 변수 사용":
            selected_features = features_all

        if selection_method not in ["Stepwise Forward(AIC-Logit)", "Stepwise Backward(AIC-Logit)"]:
            st.session_state.selected_features = selected_features
            st.session_state.selection_method = selection_method

        selected_features = st.session_state.selected_features
        if selected_features:
            st.markdown("#### 선택 변수")
            st.write(f"총 {len(selected_features):,}개")
            with st.expander("선택 변수 목록"):
                st.write(selected_features)

        threshold_for_training_metrics = st.slider("성과 산출용 기본 분류 임계값", min_value=0.05, max_value=0.95, value=0.50, step=0.01)

        if st.button("선택 변수로 모형 학습 실행", type="primary"):
            if not selected_features:
                st.error("선택된 변수가 없습니다. 변수 선정 방법을 확인하십시오.")
            else:
                try:
                    model = build_model(model_name, params)
                    model.fit(splits["X_train"][selected_features], splits["y_train"])
                    metrics = {}
                    metrics["Train"] = evaluate_model(model, splits["X_train"][selected_features], splits["y_train"], threshold_for_training_metrics)
                    if len(splits["y_valid"]) > 0:
                        metrics["Validation"] = evaluate_model(model, splits["X_valid"][selected_features], splits["y_valid"], threshold_for_training_metrics)
                    metrics["Test"] = evaluate_model(model, splits["X_test"][selected_features], splits["y_test"], threshold_for_training_metrics)

                    st.session_state.trained_model = model
                    st.session_state.trained_model_name = model_name
                    st.session_state.trained_model_params = params
                    st.session_state.selected_model_metrics = metrics
                    st.session_state.comparison_metrics = None
                    st.success("모형 학습 및 기본 성과 산출 완료")
                except Exception as exc:
                    st.error(f"모형 학습 중 오류가 발생했습니다: {exc}")

        if st.session_state.selected_model_metrics is not None:
            metrics_df = metrics_to_frame(st.session_state.selected_model_metrics)
            st.markdown("#### 선택 모형 기본 성과")
            st.dataframe(metrics_df, use_container_width=True)


# =============================================================================
# Tab 6: Performance evaluation
# =============================================================================
with tabs[5]:
    render_process_bar(6)
    st.subheader("6. 데이터마이닝 모형 성과 평가")

    if require(st.session_state.trained_model is not None, "먼저 ⑤ 변수선정·모형적용 탭에서 모형 학습을 실행하십시오."):
        model = st.session_state.trained_model
        model_name = st.session_state.trained_model_name
        features = st.session_state.selected_features
        splits = st.session_state.splits
        labels = [st.session_state.label_mapping.get("0", "0"), st.session_state.label_mapping.get("1", "1")]

        threshold = st.slider("분류 임계값 조절", min_value=0.05, max_value=0.95, value=0.50, step=0.01, key="eval_threshold")

        eval_split = st.radio("평가 데이터셋", ["Validation", "Test"], horizontal=True, index=1)
        if eval_split == "Validation" and len(splits["y_valid"]) == 0:
            st.warning("Validation Set이 없습니다. Test Set으로 평가합니다.")
            eval_split = "Test"

        X_eval = splits["X_valid"][features] if eval_split == "Validation" else splits["X_test"][features]
        y_eval = splits["y_valid"] if eval_split == "Validation" else splits["y_test"]
        eval_metrics = evaluate_model(model, X_eval, y_eval, threshold)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("AUC-ROC", f"{eval_metrics['AUC_ROC']:.4f}")
        c2.metric("Accuracy", f"{eval_metrics['Accuracy']:.4f}")
        c3.metric("Precision", f"{eval_metrics['Precision']:.4f}")
        c4.metric("Recall", f"{eval_metrics['Recall']:.4f}")
        c5.metric("F1-Score", f"{eval_metrics['F1_Score']:.4f}")

        p1, p2 = st.columns(2)
        with p1:
            st.plotly_chart(plot_confusion_matrix(eval_metrics["Confusion_Matrix"], labels), use_container_width=True)
        with p2:
            st.plotly_chart(plot_roc_curve(y_eval, eval_metrics["y_score"], f"{model_name} ROC Curve - {eval_split}"), use_container_width=True)

        st.markdown("#### 선택 모형 Train / Validation / Test 성과")
        refreshed_metrics = {
            "Train": evaluate_model(model, splits["X_train"][features], splits["y_train"], threshold),
            "Test": evaluate_model(model, splits["X_test"][features], splits["y_test"], threshold),
        }
        if len(splits["y_valid"]) > 0:
            refreshed_metrics = {
                "Train": refreshed_metrics["Train"],
                "Validation": evaluate_model(model, splits["X_valid"][features], splits["y_valid"], threshold),
                "Test": refreshed_metrics["Test"],
            }
        st.session_state.selected_model_metrics = refreshed_metrics
        metrics_df = metrics_to_frame(refreshed_metrics)
        render_dataframe_with_download(metrics_df, "선택 모형 성과", "iba_bdt_c1_selected_model_metrics.csv")

        st.markdown("#### 다른 모델들과 비교")
        st.caption("동일한 선택 변수 집합과 동일한 Train/Validation/Test 분할을 사용합니다. 비교 모델은 기본 파라미터를 사용하고, 선택 모델은 사용자가 설정한 파라미터를 사용합니다.")
        if st.button("Logit / Random Forest / SVM / MLP 비교 실행", type="primary"):
            with st.spinner("비교 모델 학습 및 평가 중..."):
                comparison_df, comparison_models = compare_models(
                    splits=splits,
                    features=features,
                    selected_model_name=model_name,
                    selected_model=model,
                    selected_params=st.session_state.trained_model_params,
                    threshold=threshold,
                    random_state=st.session_state.split_config.get("random_state", 42),
                )
                st.session_state.comparison_metrics = comparison_df
                st.session_state.comparison_models = comparison_models
            st.success("모델 비교 완료")

        if isinstance(st.session_state.comparison_metrics, pd.DataFrame) and not st.session_state.comparison_metrics.empty:
            comp_df = st.session_state.comparison_metrics
            render_dataframe_with_download(comp_df, "모델 비교 성과", "iba_bdt_c1_model_comparison.csv")

            if st.session_state.comparison_models:
                fig = go.Figure()
                for m_name, m in st.session_state.comparison_models.items():
                    try:
                        score = predict_scores(m, splits["X_test"][features])
                        fpr, tpr, _ = roc_curve(splits["y_test"], score)
                        auc = roc_auc_score(splits["y_test"], score)
                        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{m_name} AUC={auc:.3f}"))
                    except Exception:
                        continue
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
                fig.update_layout(
                    title="Model Comparison ROC Curves - Test Set",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    height=520,
                )
                st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Tab 7: Results and interpretation
# =============================================================================
with tabs[6]:
    render_process_bar(7)
    st.subheader("7. 결과 및 해석: 리포트 생성")

    if require(st.session_state.trained_model is not None, "먼저 ⑤ 탭에서 모형 학습을 실행하고 ⑥ 탭에서 성과를 확인하십시오."):
        c1, c2 = st.columns(2)
        with c1:
            project_title = st.text_input("리포트 제목", value="IBA-BDT.C1 Binary Classification Report")
        with c2:
            analyst_name = st.text_input("분석자", value="")

        threshold_report = st.slider("리포트 기준 분류 임계값", min_value=0.05, max_value=0.95, value=0.50, step=0.01, key="report_threshold")
        interpretation_note = st.text_area(
            "결과 해석 메모",
            value="",
            height=160,
            placeholder="예: Test AUC-ROC와 F1-Score를 기준으로 선택 모형의 예측 성과를 해석하고, 주요 변수의 정의 영향/부의 영향을 기술하십시오.",
        )

        model = st.session_state.trained_model
        model_name = st.session_state.trained_model_name
        features = st.session_state.selected_features
        importance_df = make_feature_importance(model_name, model, features)

        if not importance_df.empty:
            st.markdown("#### 주요 변수/중요도")
            st.dataframe(importance_df.head(30), use_container_width=True)

        if st.button("리포트 생성", type="primary"):
            report_md = generate_report(project_title, analyst_name, threshold_report, interpretation_note)
            st.session_state.report_markdown = report_md
            st.success("리포트 생성 완료")

        if st.session_state.report_markdown:
            st.markdown("#### 리포트 미리보기")
            st.markdown(st.session_state.report_markdown)
            st.download_button(
                "Markdown 리포트 다운로드",
                data=st.session_state.report_markdown.encode("utf-8-sig"),
                file_name="iba_bdt_c1_report.md",
                mime="text/markdown",
            )
            html_report = "<html><body>" + st.session_state.report_markdown.replace("\n", "<br>") + "</body></html>"
            st.download_button(
                "HTML 리포트 다운로드",
                data=html_report.encode("utf-8-sig"),
                file_name="iba_bdt_c1_report.html",
                mime="text/html",
            )

st.caption(f"© IBA-BDT.C1 | {APP_TITLE_KR} | Binary Classification")
