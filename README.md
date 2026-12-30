# 태양광 발전소 묶음 구성과 하루 전 발전량 예측

태양광 발전소 253곳을 두 집합으로 나누고, 집합마다 다음 날의 시간별 발전량을 예측해 전력 정산 손실을 줄인다.

2026 POSTECH OIBC Challenge **장려상**

<img src="assets/concept.svg" width="100%" alt="발전소별 예측 오차를 두 집합으로 묶으면 넘친 오차와 모자란 오차가 서로 지워지는 합성 예시">

## 문제

여러 발전소를 묶어 전력을 파는 사업자는 발전량을 하루 전에 약속하고, 빗나간 만큼 손실을 본다. 같은 집합 안에서는 넘친 오차와 모자란 오차가 서로 지워지므로, **어떻게 묶느냐와 얼마나 잘 맞히느냐**가 함께 중요하다.

- **집합 구성**: 각 집합의 설비용량은 20,000 kW 이상이고, 배정은 1년 동안 바꿀 수 없다.
- **예측**: 전날 17시까지 공개된 정보만으로 1년치 8,760시간을 예측한다.
- **점수**: 전력 판매 수익에서 예측 오차 손실을 뺀 금액이다. 낮 10시~15시의 오차는 3배로 계산한다.

## 접근 방법

<img src="assets/pipeline.svg" width="100%" alt="기상 예보에서 발전소별 예측을 만들고, 정수계획으로 정한 두 집합에 합산해 보정하는 흐름도">

1. **지점마다 용량을 반씩 나눈다.** 같은 기상 지점의 발전소는 예보가 같은 방향으로 빗나가기 쉽다. 지점별 용량이 두 집합에 고르게 들어가도록 혼합 정수계획을 풀었다. [portfolio.py](src/solar_forecast/portfolio.py)
2. **합쳤을 때 남는 오차를 학습한다.** 점수는 집합 합계로 매겨진다. 그래서 LightGBM 하나와 신경망 하나의 손실에 집합 합계 오차를 넣었다. [group_loss_gbm.py](src/solar_forecast/models/group_loss_gbm.py), [site_network.py](src/solar_forecast/models/site_network.py)
3. **학습은 GFS로 하고, 예측 입력은 AIFS 쪽으로 옮긴다.** ECMWF의 AI 기상 예보 AIFS는 공개 기간이 짧아 학습에 쓸 수 없었다. 그래서 예측할 때만 일사 입력을 AIFS 쪽으로 절반 옮겼다. [aifs_substitution.py](src/solar_forecast/weather/aifs_substitution.py)
4. **집합 합계를 작은 모델로 보정한다.** 발전소 예측을 더하면 한쪽으로 치우친 오차가 남는다. 과적합을 막기 위해 얕은 트리 25그루와 한낮 선형 항 하나만 썼다. [calibration.py](src/solar_forecast/calibration.py)

## 결과

<img src="assets/score_steps.svg" width="100%" alt="공식 점수의 단계별 증가분. 합계 4,566만 원">

최종 제출의 공식 점수는 **6,475,346,474원**이다. 첫 제출보다 4,566만 원 올랐고, 예보 특징과 외부 기상 예보를 넣은 단계에서 가장 크게 올랐다.

## 코드 구성

```text
src/solar_forecast/
  portfolio.py       두 집합 배정 (HiGHS 정수계획)
  features.py        기상 예보 특징
  analog_days.py     예보가 닮은 과거 날의 발전량 특징
  weather/           GFS 수집, AIFS 입력 대체
  models/            집합 손실 LightGBM, 발전소 신경망
  blend.py           모델 8종의 가중 평균
  calibration.py     집합 합계 보정
  scoring.py         정산식과 제출 형식 검사
  validation.py      검증 구간과 정보 마감 검사
```

## 실행

Python 3.11 이상이 필요하다. 예제는 대회 데이터 없이 합성 데이터로 약 10초 만에 끝난다.

```bash
pip install -e ".[dev,network]"
python examples/synthetic_demo.py
pytest
```

## 참고

- 대회 데이터는 규정상 공개할 수 없어 넣지 않았다. 최종 제출 코드의 핵심 모듈만 정리했으므로 이 저장소만으로 점수를 재현할 수는 없다.
- 기상 자료: [NOAA GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/), [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) (CC BY 4.0, 변환해 사용)
- AIFS로 입력을 옮기는 발상은 [다른 참가팀의 공개 문서](https://github.com/KTHYEONG/oibc-2026)에서 얻었다.
