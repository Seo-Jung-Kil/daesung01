"""
model.py  -  기계학습 담당 파일
=================================
이 파일은 '화면'은 전혀 모르고, 오직 다음 일만 합니다.

  1) 데이터 불러오기        load_data()
  2) 데이터 형식 검사       check_data()
  3) 결측치 처리            remove_missing()
  4) 모델 만들기            build_model()
  5) 학습 + 성능 평가       train_and_evaluate()
  6) 새로운 물 예측         predict_one()
  7) 깊이별 성능 실험       depth_experiment()

화면(app.py)은 이 함수들을 불러다 쓰기만 합니다.
이렇게 역할을 나누면 코드를 읽고 고치기가 훨씬 쉬워집니다.
"""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# SMOTE(소수 클래스 데이터를 합성해서 개수를 맞추는 방법)는
# imbalanced-learn 라이브러리에 들어 있습니다.
# 설치되어 있지 않아도 앱이 멈추지 않도록 try/except 로 감쌌습니다.
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    SMOTE_AVAILABLE = True
except Exception:  # 설치 안 됨 또는 버전 충돌
    SMOTE_AVAILABLE = False


# ---------------------------------------------------------------
# 기본 설정
# ---------------------------------------------------------------
TARGET = "Potability"  # 종속 변수(정답) 열 이름
CLASS_NAMES = ["unpotable", "potable"]  # 0 = 마실 수 없음, 1 = 마실 수 있음
SAMPLE_PATH = Path(__file__).parent / "water_potability.csv"

# 열 이름별 한국어 설명 (화면에 보여 줄 때 사용)
FEATURE_INFO = {
    "ph": "pH (산성·염기성 정도, 0~14)",
    "Hardness": "경도 (칼슘·마그네슘 양, mg/L)",
    "Solids": "총 용존 고형물 (녹아 있는 물질 양, ppm)",
    "Chloramines": "클로라민 (소독제, ppm)",
    "Sulfate": "황산염 (mg/L)",
    "Conductivity": "전기 전도도 (μS/cm)",
    "Organic_carbon": "유기 탄소 (ppm)",
    "Trihalomethanes": "트라이할로메테인 (소독 부산물, μg/L)",
    "Turbidity": "탁도 (물이 흐린 정도, NTU)",
}


# ---------------------------------------------------------------
# 1) 데이터 불러오기
# ---------------------------------------------------------------
def load_data(uploaded_file=None):
    """업로드한 파일(CSV/엑셀)이 있으면 그것을, 없으면 예시 CSV를 읽는다."""
    if uploaded_file is None:
        return pd.read_csv(SAMPLE_PATH)

    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("CSV(.csv) 또는 엑셀(.xlsx) 파일만 올릴 수 있습니다.")


# ---------------------------------------------------------------
# 2) 데이터 형식 검사
# ---------------------------------------------------------------
def check_data(df):
    """학습에 쓸 수 없는 문제가 있으면 오류 메시지 목록을 돌려준다."""
    errors = []

    if TARGET not in df.columns:
        errors.append(f"정답 열 '{TARGET}' 이(가) 없습니다.")
        return errors

    target_values = set(df[TARGET].dropna().unique())
    if not target_values.issubset({0, 1}):
        errors.append(f"'{TARGET}' 열에는 0 또는 1만 있어야 합니다.")

    feature_cols = [c for c in df.columns if c != TARGET]
    if not feature_cols:
        errors.append("입력(독립 변수) 열이 하나도 없습니다.")

    not_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if not_numeric:
        errors.append("숫자가 아닌 열이 있습니다: " + ", ".join(not_numeric))

    counts = df[TARGET].value_counts()
    if len(counts) < 2 or counts.min() < 5:
        errors.append("0과 1이 각각 최소 5개 이상 있어야 학습·평가할 수 있습니다.")

    return errors


# ---------------------------------------------------------------
# 3) 결측치 처리
# ---------------------------------------------------------------
def remove_missing(df):
    """결측치(빈칸)가 하나라도 있는 행을 삭제한다. (교과서 방식: dropna)"""
    return df.dropna(axis=0).reset_index(drop=True)


# ---------------------------------------------------------------
# 4) 모델 만들기
# ---------------------------------------------------------------
def build_model(algorithm="의사결정나무", max_depth=None, n_estimators=100,
                use_smote=False, random_state=42):
    """
    '결측치 채우기 -> (SMOTE) -> 분류 모델' 을 한 줄로 이어 붙인
    파이프라인(Pipeline)을 만든다.

    파이프라인을 쓰는 이유:
      중앙값 계산과 SMOTE 데이터 합성을 '훈련 데이터'에서만 하도록 보장한다.
      테스트 데이터 정보가 학습에 섞이면(데이터 누수) 성능이 부풀려진다.
    """
    if algorithm == "랜덤 포레스트":
        classifier = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
        )
    else:
        classifier = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)

    steps = [("imputer", SimpleImputer(strategy="median"))]  # 빈칸을 중앙값으로 채움

    if use_smote and SMOTE_AVAILABLE:
        steps.append(("smote", SMOTE(random_state=random_state)))
        steps.append(("model", classifier))
        return ImbPipeline(steps)

    steps.append(("model", classifier))
    return Pipeline(steps)


# ---------------------------------------------------------------
# 5) 학습 + 성능 평가
# ---------------------------------------------------------------
def split_xy(df):
    """독립 변수 X(정답 제외 모든 열)와 종속 변수 y(정답 열)로 나눈다."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    return X, y


def train_and_evaluate(df, algorithm="의사결정나무", max_depth=None, n_estimators=100,
                       test_size=0.3, use_smote=False, random_state=42):
    """모델을 학습하고 테스트 데이터로 성능을 평가한 결과를 딕셔너리로 돌려준다."""
    X, y = split_xy(df)

    # stratify=y : 훈련/테스트 데이터의 0과 1 비율을 원래 데이터와 같게 유지
    train_X, test_X, train_y, test_y = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = build_model(algorithm, max_depth, n_estimators, use_smote, random_state)
    model.fit(train_X, train_y)  # 학습!

    y_pred = model.predict(test_X)  # 테스트 데이터로 예측

    return {
        "model": model,
        "feature_names": list(X.columns),
        "train_size": len(train_X),
        "test_size": len(test_X),
        "train_accuracy": accuracy_score(train_y, model.predict(train_X)),
        "accuracy": accuracy_score(test_y, y_pred),
        "precision": precision_score(test_y, y_pred, zero_division=0),
        "recall": recall_score(test_y, y_pred, zero_division=0),
        "f1": f1_score(test_y, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(test_y, y_pred, labels=[0, 1]),
        "importances": pd.Series(
            model.named_steps["model"].feature_importances_, index=X.columns
        ).sort_values(ascending=False),
    }


# ---------------------------------------------------------------
# 6) 새로운 물 한 개 예측
# ---------------------------------------------------------------
def predict_one(model, values, feature_names):
    """values(열 이름 -> 값)를 받아 (예측 결과 0/1, 마실 수 있을 확률)을 돌려준다."""
    row = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
    label = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])
    return label, proba


# ---------------------------------------------------------------
# 7) 최대 깊이에 따른 성능 실험 (과대적합 관찰용)
# ---------------------------------------------------------------
def depth_experiment(df, depths=range(1, 21), test_size=0.3, use_smote=False,
                     random_state=42):
    """의사결정나무의 최대 깊이를 바꿔 가며 훈련/테스트 정확도를 기록한다."""
    rows = []
    for d in depths:
        r = train_and_evaluate(df, "의사결정나무", d, test_size=test_size,
                               use_smote=use_smote, random_state=random_state)
        rows.append({"최대 깊이": d,
                     "훈련 정확도": r["train_accuracy"],
                     "테스트 정확도": r["accuracy"]})
    return pd.DataFrame(rows).set_index("최대 깊이")


# ---------------------------------------------------------------
# 이 파일만 직접 실행하면(python model.py) 간단한 결과를 출력한다.
# ---------------------------------------------------------------
if __name__ == "__main__":
    data = load_data()
    print("데이터 크기:", data.shape)
    print("결측치 개수:\n", data.isna().sum(), "\n")

    for algo in ["의사결정나무", "랜덤 포레스트"]:
        result = train_and_evaluate(data, algorithm=algo, max_depth=None)
        print(f"[{algo}] 정확도 {result['accuracy']:.3f} | "
              f"정밀도 {result['precision']:.3f} | 재현율 {result['recall']:.3f} | "
              f"F1 {result['f1']:.3f}")
