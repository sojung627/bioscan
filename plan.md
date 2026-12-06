# Bio Scan 6주 계획

---

### 00. 프로젝트 개요

BioScan AI는 환자의 건강정보와 생활습관 데이터를 기반으로
향후 5년 이내 질환 발생 위험도와 기대수명을 추정하는 AI 기반 건강 예측 및 관리 서비스이다.
머신러닝과 딥러닝을 활용하여 개인별 건강 위험 요인을 분석하고 맞춤형 생활습관 개선 방향을 제시함으로써
질환 예방과 장기적인 건강 관리를 지원하는 것을 목표로 한다.

**주요 기능**

| 주요 기능          | 세부 내용                                     |
| ------------------ | --------------------------------------------- |
| 건강정보 입력      | 신체정보 및 건강검진 수치와 생활습관 입력     |
| 질환 위험도 예측   | 향후 5년 이내 주요 질환 발생 위험도 예측      |
| 기대수명 추정      | 개인별 건강정보 기반 기대수명 추정            |
| 위험 요인 분석     | 질환 발생에 영향을 미치는 주요 위험 요인 분석 |
| 생활습관 개선 제안 | 개인별 맞춤형 건강 관리 방향 제시             |
| 건강 시나리오 분석 | 생활습관 변화에 따른 질환 위험도 변화 추정    |
| 건강 리포트        | 예측 결과 및 주요 위험 요인 시각화            |

---

### 01. 전체 아키텍처

```
직접 입력 		PDF 		사진
 	|			 |           |
    --------------------------
    			 |
    OCR and NLP and PDF parsing
      (검사 항목 및 수치 추출)
      			 |
     사용자 확인 및 데이터 검증 
(단위 변환 or 입력값 검증 or 데이터 전처리)
			     |
           --------------  
           |			|
       질환 예측	    생존율 분석  
  (LR XGBoost MLP) (Cox DeepSurv)
  				 |
        XAI 건강 개선 추천 엔진
  (SHAP or 검증된 의료 지침 기반 규칙)
  			     |
    React 기반 건강 분석 대시보드
  (위험도 생존곡선 분석근거 PDF 보고서)
```

---

### 02. 기술 스택

| 역할 및 종류   | 기술                                        |
| -------------- | ------------------------------------------- |
| 언어           | Python 3.12                                 |
| 데이터 분석    | NumPy   Pandas   SciPy                  |
| 시각화         | Matplotlib                                  |
| 머신러닝       | Scikit-learn   XGBoost                    |
| 딥러닝         | Pytorch                                     |
| 생존 분석      | Lifelines   Scikit-survival               |
| 설명 및 분석용 | SHAP                                        |
| CV             | OpenCV   Pillow                           |
| OCR            | Tesseract   OCR                           |
| PDF 처리       | PyMuPDF                                     |
| NLP            | Regex                                       |
| 백엔드         | FastAPI   Pydantic   SQLAchemy          |
| 프론트엔드     | React(Vite)   TypeScript   Tailwind CSS |
| 데이터베이스   | PostgreSQL                                  |
| 테스트         | Pytest   Vitest                           |
| 배포           | Docker   Docker Compose                   |
| 모델 관리      | MLflow                                      |
| 버전 관리      | Git   GitHub                              |

---

### 03. 프로젝트 폴더 구조

- Notebook에서 실험 후 검증된 코드는 src로 옮겨 재사용하는 구조

```
BioScan_AI/
├── .venv/                              # 프로젝트 전용 Python 가상환경
├── .gitignore                          # Git 업로드 제외 대상 설정
├── README.md                           # 프로젝트 소개 및 실행 방법
├── requirements.in                     # 직접 사용하는 Python 라이브러리 목록
├── requirements.lock.txt               # 설치된 라이브러리 및 버전 기록
├── .env                                # 환경변수 및 민감정보 관리
├── .env.example                        # 환경변수 설정 예시
│
├── data/                               # 전체 데이터셋 관리
│   ├── raw/                            # 가공하지 않은 원본 데이터
│   │   ├── nhanes/                     # 건강검진 및 혈액검사
│   │   ├── mortality/                  # 사망 기록 및 생존 추적
│   │   ├── framingham/					# 심혈관질환 뇌졸중 고혈압
│   │   ├── rich_healthcare/			# 당뇨병 발생 예측
│   │   ├── nagala/						# 당뇨병 모델 외부 검증
│   │   └── heart_failure/              # 심부전 환자 생존분석
│   ├── interim/                        # 전처리 과정에서 생성된 중간 데이터
│   ├── processed/                      # 모델 학습용 최종 전처리 데이터
│   │   ├── diabetes/					# 당뇨병 예측용
│   │   ├── cardiovascular/				# 심혈관질환 예측용
│   │   ├── stroke/						# 뇌졸중 예측용
│   │   ├── hypertension/				# 고혈압 예측용
│   │   ├── mortality/					# 전체 사망 위험 예측용
│   │   └── heart_failure/				# 심부전 생존분석용
│   └── synthetic/                      # 기능 검증용 가상 의료 데이터
│
├── notebooks/                          # 데이터 분석 및 모델 학습 실험
│   ├── 01_data_exploration.ipynb       # 원본 데이터 구조 및 변수 확인
│   ├── 02_preprocessing.ipynb          # 데이터 병합 및 전처리
│   ├── 03_eda.ipynb                    # 탐색적 데이터 분석 및 시각화
│   ├── 04_baseline_ml.ipynb            # 머신러닝 기준 모델 학습 및 비교
│   ├── 05_deep_learning.ipynb          # PyTorch 딥러닝 모델 학습
│   ├── 06_survival_analysis.ipynb      # 통계적 생존분석 모델 학습
│   ├── 07_deep_survival.ipynb          # 딥러닝 기반 생존분석 모델 학습
│   ├── 08_explainable_ai.ipynb         # SHAP 기반 모델 예측 근거 분석
│   └── 09_document_ocr.ipynb           # 의료 문서 및 이미지 인식 실험
│
├── src/                                # AI 핵심 기능 및 재사용 모듈
│   ├── preprocessing/                  # 결측치, 이상치, 단위 변환 처리
│   ├── features/                       # 모델 입력 변수 생성 및 선택
│   ├── training/                       # ML·DL·생존분석 모델 학습
│   ├── evaluation/                     # 모델 성능 평가 및 비교
│   ├── inference/                      # 학습된 모델을 이용한 예측
│   ├── document/                       # PDF 파싱, OCR, 의료 정보 추출
│   ├── recommendation/                 # 근거 기반 건강 개선 권고
│   └── monitoring/                     # 시스템 오류 및 이상 상태 감지
│
├── artifacts/                          # 모델 학습 과정에서 생성된 결과물
│   ├── models/                         # 학습 완료된 ML·DL 모델 파일
│   ├── preprocessors/                  # 학습된 전처리기 및 인코더
│   └── metrics/                        # 모델 평가지표 및 실험 결과
│
├── backend/                            # FastAPI 백엔드 서버
│   └── app/                            # 백엔드 애플리케이션
│       ├── main.py                     # FastAPI 서버 실행 진입점
│       ├── schemas/                    # 요청 및 응답 데이터 형식 정의
│       ├── routers/                    # 기능별 API 엔드포인트 관리
│       ├── services/                   # API와 AI 모델 연결 및 업무 로직
│       └── core/                       # 서버 설정 및 공통 기능 관리
│
├── frontend/                           # React 기반 사용자 인터페이스
│
├── tests/                              # 프로젝트 기능 및 안정성 테스트
│   ├── unit/                           # 개별 함수 및 모듈 단위 테스트
│   ├── integration/                    # 모델·API 등 기능 간 통합 테스트
│   └── fixtures/                       # 테스트용 가상 검사표 및 데이터
│
├── docs/                               # 프로젝트 기술 및 학습 문서
│   ├── data_dictionary.md              # 데이터 변수명, 의미 및 단위 정의
│   ├── data_card.md                    # 데이터 출처, 구성 및 이용 조건
│   ├── model_card.md                   # 학습된 모델 정보 및 성능
│   ├── architecture.md                 # 전체 시스템 구조 및 설계 설명
│   ├── experiment_log.md               # 모델별 학습 조건 및 실험 기록
│   ├── study_notes.md                  # 코드 해석 및 개념 학습 기록
│   └── limitations.md                  # 프로젝트 한계 및 개선 방향
│
└── docker-compose.yml                  # 서비스별 Docker 컨테이너 통합 관리
```

#### 폴더 구분

| 폴더                    | 역할                  | 저장 파일명               |
| ----------------------- | --------------------- | ------------------------- |
| data/raw                | 원본 데이터           | .xpt   .dat   .csv    |
| data/interim            | 중간 가공 데이터      | merged.csv                |
| data/processed          | 학습용 최종 데이터    | train.csv   test.csv    |
| notebooks               | 공부 및 실험하는 코드 | .ipynb                    |
| src                     | 실제 서비스용 코드    | .py                       |
| artifacts/models        | 학습된 모델           | .pt   .joblib   .json |
| artifacts/preprocessors | 학습된 전처리 객체    | scaler.joblib             |
| artifacts/metrics       | 모델 성능 결과        | evaluation.json           |
| docs                    | 필요한 이미지         | .png                      |

#### 모델 개발부터 서비스 연결까지

```
data/raw - 원본 의료 데이터 수집
⬇️⬇️⬇️
data/interim   - 데이터 병합 및 중간 가공
⬇️⬇️⬇️
data/processed - 학습용 데이터 완성
⬇️⬇️⬇️
notebooks     - 알고리즘 공부 및 모델 실험
⬇️⬇️⬇️
src/training  - 검증된 학습 코드 모듈화
⬇️⬇️⬇️
artifacts     - 학습된 모델과 전처리기 저장
⬇️⬇️⬇️
src/inference - 저장된 모델로 예측
⬇️⬇️⬇️
backend  - 예측 기능을 API로 제공
⬇️⬇️⬇️
frontend - 사용자에게 분석 결과 제공
```

---

### 04. 주간 단순 계획

#### 1주차 - 의료데이터 수집 및 전처리

| 일차  | 개발 및 학습                                                                    | 결과물                        |
| ----- | ------------------------------------------------------------------------------- | ----------------------------- |
| DAY 1 | 개발환경 생성<br />Git 초기화프로젝트 요구사항 정의<br />Framingham 데이터 신청 | README.md<br />가상환경(venv) |
| DAY 2 | NHANES XPT 및 사망 추적 DAT 다운로드<br />공식 코드북 열람                      | 원본 데이터                   |
| DAY 3 | XPT 및 고정폭 DAT 읽기<br />변수선정<br />데이터 딕셔너리 작성                 | Notebook 01                   |
| DAY 4 | SEQN 기준 병합<br />중복값 누락값 특수코드 처리                                 | Notebook 02                   |
| DAY 5 | 연령별 성별 검사 항목별 EDA 및 이상치 분석                                      | Notebook 03                   |
| DAY 6 | 추적기간 및 Target 정의<br />과거 조사 연도로 확장<br />데이터 분할             | 학습용  데이터               |
| DAY 7 | 전처리 테스트<br />오류 수정                                                    | Data Card                     |

#### 1주차 - 학습 통과기준

- [ ] 모든 원본 파일과 출처를 기록했다.
- [ ] 사망 추적 파일의 열 위치를 CDC 공식 읽기 스크립트와 대조했다.
- [ ] 참가자 ID의 중복 병합이 발생하지 않는다.
- [ ] 결측값과 실제 수치 0을 구별했다.
- [ ] 미래에 얻어진 정보를 입력 데이터에 포함하지 않았다.
- [ ] 학습·검증·테스트 데이터를 먼저 분리했다.
- [ ] 각 데이터셋의 추적 기간과 사건 발생 수를 확인했다.

---

#### 2주차 - 머신러닝 및 딥러닝 위험 예측

| 일자   | 개발 및 학습                                      | 결과물        |
| ------ | ------------------------------------------------- | ------------- |
| DAY 8  | 5년 위험 예측 Target 확정<br />클래스 불균형 분석 | Target 정의서 |
| DAY 9  | Logistic Regression 모델 구현                     | Notebook 04   |
| DAY 10 | XGBoost 구현 및 검증 데이터 기반 튜닝             | XGBoost 모델  |
| DAY 11 | PyTorch Dataset<br />DataLoader<br />MLP 구현     | Notebook 05   |
| DAY 12 | 학습 루프<br />역전파<br />Early Stopping 구현    | MLP 모델      |
| DAY 13 | 성능 비교<br />확률 보정<br />SHAP 분석           | 모델 비교표   |
| DAY 14 | 코드 오류 수정<br />단위 테스트                   | 실험 보고서   |

#### 2주차 - 통과 기준

- [ ] LR, XGBoost, MLP를 동일한 데이터 분할에서 비교했다.
- [ ] 결측값 대체와 표준화는 학습 데이터에서만 fit() 했다.
- [ ] 테스트 데이터를 모델 튜닝에 사용하지 않았다.
- [ ] 검증 데이터로 임계값을 결정했다.
- [ ] 정확도뿐 아니라 AUPRC와 Calibration을 확인했다.
- [ ] 모델별 실험 조건, Seed, Hyperparameter를 기록했다.

---

#### 3주차 - 생존분석 및 Deep Survival Learning

| 일자   | 개발 및 학습                                           | 결과물      |
| ------ | ------------------------------------------------------ | ----------- |
| DAY 15 | Survival Function<br />Hazard Function, Censoring 공부 | 이론 공부   |
| DAY 16 | Kaplan-Meier 생존곡선 구현                             | 생존 곡선   |
| DAY 17 | Cox Proportional Hazards 구현                          | Notebook 06 |
| DAY 18 | Random Survival Forest 구현                            | 비교 모델   |
| DAY 19 | PyTorch 기반 DeepSurv 구현                             | Notebook 07 |
| DAY 20 | 생존확률 산출 <br />모델 평가 및 비교                  | 평가 보고서 |
| DAY 21 | 수식 복습<br />오류 수정                               | Model Card  |

#### 3주차 - 통과 기준

- [ ] 중도절단 데이터를 정상적으로 처리했다.
- [ ] Cox 모델과 DL 모델의 차이를 설명할 수 있다.
- [ ] 위험 점수와 실제 확률을 구분했다.
- [ ] 기준 위험함수는 학습 데이터에서만 추정했다.
- [ ] 모든 생존확률이 0~1 사이에 있다.
- [ ] 시간이 지날수록 생존확률이 증가하지 않는다.
- [ ] 학습 데이터가 뒷받침하는 기간까지만 예측한다.
- [ ] 연령별·성별 성능 차이를 검토했다.

---

#### 4주차 - 의료 문서 인식 및 데이터 추출

| 일자   | 개발 및 학습                                   | 결과물           |
| ------ | ---------------------------------------------- | ---------------- |
| DAY 22 | PDF 구조<br />텍스트 PDF와 스캔 PDF 구분       | PDF 파서         |
| DAY 23 | Tesseract OCR<br />한글 및 영어 인식 환경 구성 | OCR 모듈         |
| DAY 24 | OpenCV 이미지 전처리 <br />회전 및 대비 보정   | 이미지 처리 모듈 |
| DAY 25 | Regex 기반 검사 항목 및 수치 추출              | NPL 파서         |
| DAY 26 | 의료 용어 매핑 및 검사 단위 변환               | 표준화 모듈      |
| DAY 27 | 추출 신뢰도 및 사용자 수정 기능 설계           | 검증 모듈        |
| DAY 28 | 검사표 테스트<br />오류 수정                   | OCR 평가 보고서  |

#### 4주차 - 통과 기준

- [ ] 텍스트 PDF와 스캔 PDF를 구분한다.
- [ ] 검사 결과와 정상 참고치를 구분한다.
- [ ] 소수점을 정확히 처리한다.
- [ ] 검사 항목별 단위 변환 테스트가 통과한다.
- [ ] 누락값을 임의의 정상 수치로 채우지 않는다.
- [ ] 인식하지 못한 값은 사용자에게 확인을 요청한다.
- [ ] 실제 개인정보가 포함된 검사표를 GitHub에 올리지 않는다.

---

#### 5주차 - 백엔드 프론트엔드 XAI 서비스 구현

| 일자   | 개발 및 학습                                          | 결과물         |
| ------ | ----------------------------------------------------- | -------------- |
| DAY 29 | FastAPI 프로젝트 생성<br />Pydantic Schema 작성       | API 구조       |
| DAY 30 | 모델 로딩, 전처리, 추론 API 구현                      | Prediction API |
| DAY 31 | PDF 사진 업로드 및 문서 추출 API                     | OCR API        |
| DAY 32 | SHAP 분석<br />의료 권고 규칙 엔진                    | Explain API    |
| DAY 33 | React 입력폼 화면 만들기<br />문서 확인 화면 만들기  | 입력 페이지    |
| DAY 34 | 분석 대시보드, 생존곡선, PDF 보고서                   | 결과 페이지    |
| DAY 35 | API 연동 테스트<br />문서 정리                        | 통합 서비스    |

#### 5주차 - 통과 기준

- [ ] 학습과 서비스에서 동일한 전처리 코드를 사용한다.
- [ ] 모델이 요구하는 입력 변수와 API Schema가 일치한다.
- [ ] 지원하지 않는 질환은 예측하지 않는다.
- [ ] 결측값과 단위 오류를 적절히 처리한다.
- [ ] OCR 결과는 사용자 확인 이후 모델에 전달한다.
- [ ] SHAP 결과를 질환의 확정적 원인이라고 설명하지 않는다.
- [ ] 의료 권고의 출처를 표시한다.
- [ ] 보고서에 모델의 한계와 적용 범위를 명시한다.

---

#### 6주차 - 통합 검증 및 보안 그리고 자체 모니터링 및 배포

| 일자   | 개발 및 학습                                           | 결과물            |
| ------ | ------------------------------------------------------ | ----------------- |
| DAY 36 | 전처리 및 모델 테스트<br />API 단위 테스트             | Unit Test         |
| DAY 37 | 문서 업로드부터 분석 결과까지 통합 테스트              | Integration Test  |
| DAY 38 | 개인정보 보호<br />파일 검증<br />오류 처리            | Security Test     |
| DAY 39 | 자체 모니터링 기능 <br />오류 보고 기능               | Monitoring Module |
| DAY 40 | Docker 및 Compose 환경 구성                            | 실행 환경         |
| DAY 41 | 새 환경에서 재현 테스트<br />최종 모델 평가            | 검증 보고서       |
| DAY 42 | README.md 작성<br />기술 문서 작성<br />시연 영상 저장 | 최종 포트폴리오   |

---

### 05. 최종 프로젝트 완료 체크리스트

**데이터**

- [ ] 공식 데이터 확보 및 데이터 딕셔너리 작성
- [ ] 데이터 전처리 및 누수 방지 검증

**ML / DL**

- [ ] Logistic Regression 구현
- [ ] XGBoost 구현
- [ ] PyTorch MLP 구현
- [ ] 모델 성능 및 확률 보정 비교

**생존 분석**

- [ ] 모델 성능 및 확률 보정 비교
- [ ] Kaplan-Meier 구현
- [ ] Cox PH 구현
- [ ] Random Survival Forest 구현
- [ ] DeepSurv 구현
- [ ] 생존분석 모델 평가

**OCR / NLP**

- [ ] 텍스트 PDF 파서 구현
- [ ] 사진 및 스캔 PDF OCR 구현
- [ ] 의료 용어 및 단위 표준화
- [ ] 추출값 사용자 검증 기능

**서비스**

- [ ] FastAPI 추론 API 구현
- [ ] React 대시보드 구현
- [ ] SHAP 기반 설명 기능
- [ ] 근거 기반 건강 개선 안내
- [ ] PDF 분석 보고서 생성

**검증 / 배포**

- [ ] 자체 모니터링 구현
- [ ] 보안 및 개인정보 보호 테스트
- [ ] 단위 및 통합 테스트
- [ ] Docker 재현 테스트

**포트폴리오**

- [ ] README 및 Model Card 작성
- [ ] 코드 주석 및 학습 기록 완성
- [ ] 프로젝트 시연 영상 제작
