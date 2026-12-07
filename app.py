"""
app.py  -  웹 화면 담당 파일 (Streamlit)
=======================================
실행 방법:  python -m streamlit run app.py

화면 구성
  왼쪽 사이드바 : 데이터 선택, 결측치 처리, 알고리즘·하이퍼파라미터 설정
  가운데 탭     : ① 데이터 살펴보기  ② 학습·평가  ③ 나무 구조
                  ④ 물 예측하기      ⑤ 성능 개선 실험
"""

import matplotlib

matplotlib.use("Agg")  # 화면 없는 서버에서도 그래프를 그리도록 설정
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

import model as ml  # 우리가 만든 model.py 를 ml 이라는 이름으로 불러옴

# ---------------------------------------------------------------
# 페이지 기본 설정
# ---------------------------------------------------------------
st.set_page_config(page_title="AI 물 음용 가능성 예측", page_icon="💧", layout="wide")

st.title("💧 이 물은 먹을 수 있는 물일까?")
st.write(
    "물의 성분 9가지로 **마실 수 있는 물(1)** 인지 **마실 수 없는 물(0)** 인지 "
    "분류하는 기계학습 웹 앱입니다. 왼쪽 메뉴에서 설정을 바꾸면 결과가 바로 바뀝니다."
)
st.caption("⚠️ 교육용 실습 앱입니다. 예측 결과를 실제 식수 안전 판정에 사용하지 마세요.")


# ---------------------------------------------------------------
# 사이드바: 설정 메뉴
# ---------------------------------------------------------------
st.sidebar.header("1. 데이터 선택")
source = st.sidebar.radio("어떤 데이터를 쓸까요?", ["예시 데이터 사용", "내 파일 업로드"])

uploaded = None
if source == "내 파일 업로드":
    uploaded = st.sidebar.file_uploader("CSV 또는 엑셀 파일", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("👈 왼쪽에서 파일을 올려 주세요. 'Potability' 열(0/1)이 있어야 합니다.")
        st.stop()


@st.cache_data  # 같은 파일은 한 번만 읽어서 속도를 높임
def get_sample():
    return ml.load_data()


try:
    raw = get_sample() if uploaded is None else ml.load_data(uploaded)
except Exception as e:
    st.error(f"파일을 읽지 못했습니다: {e}")
    st.stop()

problems = ml.check_data(raw)
if problems:
    st.error("데이터 형식에 문제가 있습니다.")
    for p in problems:
        st.write("•", p)
    st.stop()

st.sidebar.header("2. 결측치 처리")
missing_method = st.sidebar.radio(
    "빈칸(결측치)을 어떻게 할까요?",
    ["행 삭제 (교과서 방식)", "중앙값으로 채우기"],
    help="행 삭제: 빈칸이 있는 행을 지웁니다. 중앙값: 훈련 데이터의 중앙값으로 채웁니다.",
)
data = ml.remove_missing(raw) if missing_method.startswith("행 삭제") else raw

st.sidebar.header("3. 모델 설정")
algorithm = st.sidebar.radio("알고리즘", ["의사결정나무", "랜덤 포레스트"])

no_limit = st.sidebar.checkbox("최대 깊이 제한 없음", value=False)
max_depth = None if no_limit else st.sidebar.slider("최대 깊이 (max_depth)", 1, 20, 5)

n_estimators = 100
if algorithm == "랜덤 포레스트":
    n_estimators = st.sidebar.slider("나무 개수 (n_estimators)", 10, 300, 100, step=10)

test_ratio = st.sidebar.slider("테스트 데이터 비율", 0.1, 0.5, 0.3, step=0.05)

if ml.SMOTE_AVAILABLE:
    use_smote = st.sidebar.checkbox(
        "SMOTE로 0/1 개수 맞추기", value=False,
        help="훈련 데이터에서만 '마실 수 있는 물' 데이터를 합성해 개수를 맞춥니다.",
    )
else:
    use_smote = False
    st.sidebar.caption("SMOTE를 쓰려면 imbalanced-learn 라이브러리가 필요합니다.")

random_state = st.sidebar.number_input("random_state (같은 숫자 = 같은 결과)", 0, 9999, 42)


# ---------------------------------------------------------------
# 모델 학습 (설정이 같으면 다시 계산하지 않도록 캐시)
# ---------------------------------------------------------------
@st.cache_resource
def run_training(df, algorithm, max_depth, n_estimators, test_ratio, use_smote, random_state):
    return ml.train_and_evaluate(df, algorithm, max_depth, n_estimators,
                                 test_ratio, use_smote, random_state)


result = run_training(data, algorithm, max_depth, n_estimators, test_ratio,
                      use_smote, int(random_state))
features = result["feature_names"]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["① 데이터 살펴보기", "② 학습·평가", "③ 나무 구조", "④ 물 예측하기", "⑤ 성능 개선 실험"]
)

# ---------------------------------------------------------------
# ① 데이터 살펴보기
# ---------------------------------------------------------------
with tab1:
    st.subheader("데이터 미리보기 (처음 10행)")
    st.dataframe(raw.head(10))

    c1, c2, c3 = st.columns(3)
    c1.metric("원본 행 수", f"{len(raw):,}")
    c2.metric("학습에 쓰는 행 수", f"{len(data):,}")
    c3.metric("입력 열(독립 변수) 수", len(features))

    st.subheader("열별 결측치 개수  (data.isna().sum())")
    st.bar_chart(raw.isna().sum())

    st.subheader("정답(Potability) 분포")
    counts = data[ml.TARGET].value_counts().sort_index()
    counts.index = ["0: 마실 수 없음", "1: 마실 수 있음"][: len(counts)]
    st.bar_chart(counts)
    st.caption("두 막대의 높이가 많이 다르면 '클래스 불균형'입니다. SMOTE 옵션을 켜서 비교해 보세요.")

    st.subheader("통계 요약  (data.describe())")
    st.dataframe(data.describe().round(2))

    with st.expander("열 이름 설명 보기"):
        for col in features:
            st.write(f"**{col}** — {ml.FEATURE_INFO.get(col, '(설명 없음)')}")

# ---------------------------------------------------------------
# ② 학습·평가
# ---------------------------------------------------------------
with tab2:
    st.subheader(f"{algorithm} 모델 성능")
    st.write(f"훈련 데이터 {result['train_size']:,}개로 학습하고, "
             f"테스트 데이터 {result['test_size']:,}개로 평가했습니다.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("정확도", f"{result['accuracy']:.3f}")
    m2.metric("정밀도", f"{result['precision']:.3f}")
    m3.metric("재현율", f"{result['recall']:.3f}")
    m4.metric("F1-score", f"{result['f1']:.3f}")
    st.caption(f"참고: 훈련 데이터 정확도 = {result['train_accuracy']:.3f}  "
               "(테스트 정확도보다 훨씬 높으면 과대적합을 의심하세요)")

    with st.expander("각 지표의 뜻"):
        st.markdown(
            "- **정확도**: 전체 중 맞힌 비율\n"
            "- **정밀도**: '마실 수 있다'고 예측한 것 중 실제로 마실 수 있는 비율\n"
            "- **재현율**: 실제로 마실 수 있는 물 중 모델이 찾아낸 비율\n"
            "- **F1-score**: 정밀도와 재현율의 조화 평균"
        )

    left, right = st.columns(2)
    with left:
        st.subheader("혼동 행렬")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        cm = result["confusion_matrix"]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
        ax.set_xticks([0, 1], ml.CLASS_NAMES)
        ax.set_yticks([0, 1], ml.CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        st.caption("세로 = 실제 정답, 가로 = 모델 예측. 대각선(왼쪽 위→오른쪽 아래)이 맞힌 개수입니다.")

    with right:
        st.subheader("특성 중요도")
        st.bar_chart(result["importances"])
        st.caption("막대가 길수록 모델이 판단할 때 많이 사용한 성분입니다.")

# ---------------------------------------------------------------
# ③ 나무 구조
# ---------------------------------------------------------------
with tab3:
    tree_model = result["model"].named_steps["model"]
    if algorithm == "랜덤 포레스트":
        st.info(f"랜덤 포레스트는 나무 {n_estimators}그루의 투표로 결정합니다. 그중 첫 번째 나무를 보여 줍니다.")
        tree_model = tree_model.estimators_[0]

    real_depth = tree_model.get_depth()
    show_depth = st.slider("그림에 표시할 깊이", 1, max(1, min(real_depth, 6)), min(3, max(1, real_depth)))
    st.caption(f"이 나무의 실제 깊이는 {real_depth}입니다. 너무 깊으면 그림이 복잡하므로 위쪽만 그립니다.")

    fig, ax = plt.subplots(figsize=(4 * 2 ** min(show_depth, 4) / 2, 2.2 * show_depth + 2))
    plot_tree(tree_model, max_depth=show_depth, feature_names=features,
              class_names=ml.CLASS_NAMES, filled=True, rounded=True, fontsize=9, ax=ax)
    st.pyplot(fig)
    st.caption("각 상자: 질문(예: Sulfate <= 258.9) / gini(불순도) / samples(데이터 수) / class(다수 클래스)."
               " 질문이 참이면 왼쪽, 거짓이면 오른쪽으로 내려갑니다.")

# ---------------------------------------------------------------
# ④ 물 예측하기
# ---------------------------------------------------------------
with tab4:
    st.subheader("물의 성분을 입력하면 AI가 판단합니다")
    st.write("처음 값은 데이터의 중앙값입니다. 값을 바꿔 보세요.")

    values = {}
    cols = st.columns(3)
    for i, f in enumerate(features):
        col_data = data[f].dropna()
        values[f] = cols[i % 3].number_input(
            ml.FEATURE_INFO.get(f, f),
            min_value=float(col_data.min()), max_value=float(col_data.max()),
            value=float(col_data.median()), key=f"input_{f}",
        )

    if st.button("💧 예측하기", type="primary"):
        label, proba = ml.predict_one(result["model"], values, features)
        if label == 1:
            st.success(f"마실 수 있는 물(1)로 예측했습니다. (확률 {proba:.0%})")
        else:
            st.error(f"마실 수 없는 물(0)로 예측했습니다. (마실 수 있을 확률 {proba:.0%})")
        st.caption(f"이 모델의 테스트 정확도는 {result['accuracy']:.1%}입니다. 틀릴 수 있다는 점을 기억하세요.")

# ---------------------------------------------------------------
# ⑤ 성능 개선 실험
# ---------------------------------------------------------------
with tab5:
    st.subheader("실험 1. 최대 깊이에 따른 정확도 (의사결정나무)")
    st.write("깊이가 깊어질수록 훈련 정확도는 계속 오르지만 테스트 정확도는 어느 순간 멈추거나 떨어집니다. "
             "이 현상을 **과대적합**이라고 합니다.")

    @st.cache_data
    def cached_depth_experiment(df, test_ratio, use_smote, random_state):
        return ml.depth_experiment(df, range(1, 21), test_ratio, use_smote, random_state)

    exp = cached_depth_experiment(data, test_ratio, use_smote, int(random_state))
    st.line_chart(exp)
    best = exp["테스트 정확도"].idxmax()
    st.write(f"➡️ 테스트 정확도가 가장 높은 깊이: **{best}** "
             f"(정확도 {exp.loc[best, '테스트 정확도']:.3f})")

    st.subheader("실험 2. 의사결정나무 vs 랜덤 포레스트")

    @st.cache_data
    def cached_compare(df, max_depth, test_ratio, use_smote, random_state):
        rows = []
        for algo in ["의사결정나무", "랜덤 포레스트"]:
            r = ml.train_and_evaluate(df, algo, max_depth, 100, test_ratio, use_smote, random_state)
            rows.append({"알고리즘": algo, "정확도": r["accuracy"], "정밀도": r["precision"],
                         "재현율": r["recall"], "F1-score": r["f1"]})
        return pd.DataFrame(rows).set_index("알고리즘").round(3)

    st.dataframe(cached_compare(data, max_depth, test_ratio, use_smote, int(random_state)))
    st.caption("같은 데이터·같은 깊이 설정으로 두 알고리즘을 비교한 결과입니다 (랜덤 포레스트 나무 100그루).")
