# 💧 AI 물 음용 가능성 예측 웹 앱

물의 성분 9가지(pH, 경도, 황산염 등)로 **마실 수 있는 물(1) / 마실 수 없는 물(0)** 을 분류하는
고등학교 인공지능 수업용 기계학습 웹 앱입니다. (Streamlit + scikit-learn)

## 파일 구성

| 파일 | 역할 |
| --- | --- |
| `model.py` | 데이터 불러오기·검사, 결측치 처리, 의사결정나무/랜덤 포레스트 학습, 성능 평가 |
| `app.py` | Streamlit 웹 화면 (데이터 탐색, 학습·평가, 나무 구조, 예측, 성능 개선 실험) |
| `requirements.txt` | 설치할 라이브러리 목록 |
| `water_potability.csv` | 캐글 Water Quality 데이터 (3,276행, 10열) |
| `README.md` | 이 설명서 |

## 실행 방법

### GitHub Codespace (설치 없이 브라우저에서)
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
오른쪽 아래 알림에서 **Open in Browser** 를 누르면 앱이 열립니다 (포트 8501).

### 내 컴퓨터 (Windows)
```bat
cd %USERPROFILE%\ML_Project
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

### 모델만 빠르게 확인
```bash
python model.py
```

## Streamlit Community Cloud 배포
1. https://share.streamlit.io 에 GitHub 계정으로 로그인하고 GitHub 연결을 승인합니다.
2. **Create app** → Repository: `내아이디/ML_Project`, Branch: `main`, Main file path: `app.py`
3. **Deploy** 를 누르면 몇 분 뒤 `https://....streamlit.app` 주소가 생깁니다.

## 업로드 데이터 형식
- `Potability` 열이 있어야 하며 값은 0 또는 1
- 나머지 열은 모두 숫자
- 0과 1이 각각 5개 이상

## 주의
- 교육용 앱입니다. 예측 결과를 실제 식수 안전 판정에 사용하지 마세요.
- 공개 저장소에 올린 데이터는 누구나 내려받을 수 있습니다. 데이터의 출처와 라이선스를 확인한 뒤 공개하세요.
