# V17 Upgrade Pipeline

독립형 V17 틱 데이터 업그레이드 모듈 - 47컬럼 → 126컬럼 스키마 변환

## 개요

V17 Upgrade Pipeline은 기존 47컬럼 틱 데이터를 126컬럼 V17 스키마로 업그레이드하는 독립형 파이썬 모듈입니다.

**핵심 기능:**
- ✅ 미래 데이터 누설 방지 (`shift(1)`, `closed='right'`)
- ✅ S_* 지표: 1초 기반 시간창 지표 (36개)
- ✅ T_* 지표: 틱 기반 가변 윈도우 지표 (36개)
- ✅ 통일된 명칭: `midprice` 전용, `S_max_cancel_1s_proxy` 표준

## 설치

모듈은 독립 실행 가능하며 추가 설치가 필요 없습니다. 필요한 의존성:

```bash
pip install pandas numpy
```

## 사용법

### 기본 실행

```bash
python -m v17_upgrade.cli upgrade \
  --in "input_data.csv" \
  --out "output_v17.csv"
```

### 고급 옵션

```bash
python -m v17_upgrade.cli upgrade \
  --in "D:/data/072770_44indicators_realtime_20250910_clean.csv" \
  --out "D:/data/072770_v17_126cols.csv" \
  --s-windows 5 10 30 45 \
  --t-windows 5 10 30 45 \
  --tick-halflife 8
```

**파라미터:**
- `--in`: 입력 CSV 파일 경로 (필수)
- `--out`: 출력 CSV 파일 경로 (필수)
- `--s-windows`: S_* 지표 시간창 (초 단위, 기본값: 5 10 30 45)
- `--t-windows`: T_* 지표 시간창 (초 단위, 기본값: 5 10 30 45)
- `--tick-halflife`: 틱 윈도우 추정용 EMA halflife (기본값: 8)

## 파이프라인 단계

1. **CSV 로드**: pandas로 데이터 읽기
2. **스키마 변환**: 컬럼 리네임 + 품질 플래그 추가
3. **S_* 지표 생성**: 1초 리샘플 기반 시간창 지표
4. **T_* 지표 생성**: 틱 기반 가변 윈도우 지표
5. **ret_1tick 계산**: 1틱 수익률
6. **컬럼 재정렬**: 126컬럼 타겟 스키마 순서로 정렬
7. **품질 리포트**: `reports/upgrade_<timestamp>.md` 생성
8. **CSV 저장**: 최종 결과 저장

## 출력

### 출력 CSV
- 126컬럼 V17 스키마
- UTF-8 인코딩
- 헤더 포함

### 품질 리포트
`reports/upgrade_<timestamp>.md` 파일에 다음 내용 포함:
- 컬럼 수 검증 (126개 확인)
- 필수 컬럼 존재 여부
- NaN 비율 상위 10개
- S_* / T_* 블록별 커버리지
- 미래 누설 방지 체크리스트

## 126 컬럼 스키마 구성

### 기본 컬럼 (47개)
- 타임스탬프: `ts`
- 가격/거래: `symbol`, `current_price`, `midprice`, `volume`, etc.
- 기술 지표: `ma5`, `rsi14`, `disparity`, `stoch_k`, etc.
- 호가창: `bid1~5`, `ask1~5`, `bid1_qty~bid5_qty`, `ask1_qty~ask5_qty`
- 품질 플래그: `is_halt`, `is_missing`, `quality_flag`

### S_* 지표 (39개)
**시간창별 지표 (4개 창 × 9개 지표 = 36개):**
- `S_levels_touched_{w}s`: 고유 가격 레벨 수
- `S_uptick_streak_len_{w}s`: 연속 상승 초 수
- `S_depth_depletion_L1_3_{w}s`: 호가 깊이 고갈률
- `S_sweep_ratio_{w}s`: 스윕 비율
- `S_trade_size_entropy_{w}s`: 거래 크기 엔트로피
- `S_intertrade_time_CV_{w}s`: 틱 간격 변동계수
- `S_cancel_to_trade_ratio_proxy_{w}s`: 취소/거래 비율
- `S_imbalance_persistence_L1_3_{w}s`: 불균형 지속성
- `S_spread_change_{w}s`: 스프레드 변화율

**1초 극값 지표 (3개):**
- `S_max_upr_1s`: 최대 상승 비율
- `S_min_depth_L1_3_1s`: 최소 호가 깊이
- `S_max_cancel_1s_proxy`: 최대 취소량

### T_* 지표 (36개)
**시간창별 지표 (4개 창 × 9개 지표 = 36개):**
- S_*와 동일한 9개 메트릭, 틱 기반 계산
- 가변 틱 윈도우 사용 (ticks_per_sec 기반 추정)

### 수익률 (2개)
- `ret_1s`: 1초 수익률
- `ret_1tick`: 1틱 수익률

## 핵심 구현 사항

### 1. 미래 데이터 누설 방지

**S_* 지표:**
```python
# 1초 리샘플 후 shift(1) 적용
resampled = gdf.resample('1s', closed='right').agg(...)
resampled = resampled.shift(1)  # 동일 초 미래 데이터 차단
```

**롤링 윈도우:**
```python
# closed='right' 사용 - 현재 시점 포함, 미래 제외
series.rolling('5s', closed='right').mean()
```

### 2. S_levels_touched 정의

"고유 가격 레벨 카운트" 구현:

```python
# 틱 크기 추정
tick_size = diffs.quantile(0.10)

# 가격 스냅핑
snapped = (price / tick_size).round()

# 윈도우 내 고유 레벨 카운트
levels = snapped.rolling('5s').apply(lambda x: pd.Series(x).nunique())
```

### 3. T_* 가변 틱 윈도우

```python
# ticks_per_sec 기반 윈도우 크기 추정
tick_window = ema(ticks_per_sec, halflife=8) * window_seconds

# Deque 기반 단일 패스 구현
for i in range(n):
    window_size = tick_window[i]
    # ... deque sliding window logic
```

## 모듈 구조

```
v17_upgrade/
├── __init__.py          # 패키지 초기화
├── cli.py              # CLI 엔트리포인트
├── schema.py           # 스키마 관리 (리네임, 검증, 재정렬)
├── time_windows.py     # 시간창 유틸리티 (EMA, 리샘플)
├── s_features.py       # S_* 지표 생성
├── t_features.py       # T_* 지표 생성
├── quality.py          # 품질 리포트 생성
└── README.md           # 이 문서
```

## 문제 해결

### "ticks_per_sec column required" 오류
T_* 지표 생성에는 `ticks_per_sec` 컬럼이 필수입니다. 입력 CSV에 해당 컬럼이 없으면 먼저 추가해야 합니다.

### 메모리 부족
대용량 파일의 경우 symbol별로 분할 처리하거나, 청크 단위로 처리하는 것을 권장합니다.

### NaN 값이 많음
품질 리포트에서 NaN 비율이 높은 컬럼을 확인하고, 입력 데이터의 필수 컬럼 존재 여부를 점검하세요.

## 완료 조건 (AC)

- ✅ 최종 컬럼 정확히 126개
- ✅ `S_max_cancel_1s_proxy` 명칭 사용 (유일)
- ✅ `S_levels_touched_*s` "고유 가격 레벨 카운트" 정의로 동작
- ✅ `midprice`만 사용 (`mid_price` 금지)
- ✅ 품질 리포트 생성 (`reports/upgrade_*.md`)

## 라이선스

Internal use only.

## 변경 이력

### 2025-11-02: v17.0.0 초기 릴리스
- Modify 3.md 및 Modify 4.md 명세 기반 완전 구현
- 독립형 모듈 구조로 설계
- 미래 누설 방지 완전 구현
- 126컬럼 스키마 완전 지원
