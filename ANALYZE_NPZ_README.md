# NPZ 파일 분석 도구 (analyze_npz.py)

NPZ 파일에 저장된 캐시 히트 비율(cache hit ratio)과 유틸리티(utility) 데이터를 분석하고 시각화하는 도구입니다.

## 주요 기능

1. **파일 정보 출력**: NPZ 파일의 모든 키와 데이터 구조 표시
2. **통계 요약**: 평균, 최소값, 최대값, 표준편차 등
3. **Top/Bottom N 컨텐츠 분석**: 다양한 메트릭별로 상위/하위 컨텐츠 표시
4. **시각화**: 6개의 그래프로 데이터 시각화
5. **CSV 내보내기**: 분석 결과를 CSV 파일로 저장

## 사용법

### 기본 사용 (통계 + Top 10 + 그래프)
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz
```

### 통계만 보기 (그래프 생략)
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --no-plot
```

### 전체 컨텐츠 데이터 보기
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --show-all --no-plot
```

### 전체 컨텐츠를 파일로 저장
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --full-output all_contents.txt
```

### Top 20 컨텐츠만 분석
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --top 20
```

### 그래프를 파일로 저장
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --save-plots
```

### CSV로 내보내기
```bash
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --export-csv
```

### 옵션 조합
```bash
# 전체 데이터 저장 + Top 50 분석 + 그래프 저장 + CSV 내보내기
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --full-output all.txt --top 50 --save-plots --export-csv
```

## 옵션 설명

- `--save-plots`: 그래프를 화면에 표시하지 않고 PNG 파일로 저장
- `--top N`: Top N 분석에서 표시할 컨텐츠 수 (기본값: 10)
- `--export-csv`: 분석 결과를 CSV 파일로 내보내기
- `--no-plot`: 그래프 생성을 건너뛰고 통계만 표시
- `--show-all`: 전체 컨텐츠 데이터를 콘솔에 출력 (100개 이상이면 처음/마지막 20개만)
- `--full-output FILE`: 전체 컨텐츠 데이터를 지정한 파일에 저장
- `-h, --help`: 도움말 표시

## 출력 내용

### 1. 파일 정보
- NPZ 파일에 포함된 모든 키
- 각 배열의 shape와 dtype

### 2. 요약 통계
- **전체 통계**: 평균 캐시 히트 비율, 총 유틸리티
- **Cache Hit Ratio 통계**: Min, Max, Mean, Median, Std Dev
- **Utility 통계**: Min, Max, Mean, Median, Std Dev, Sum
- **Request Count 통계**: Total, Min, Max, Mean, Median
- **Hit Count 통계**: Total, Min, Max, Mean, Median

### 3. Top N 컨텐츠 분석
- Cache Hit Ratio 기준 Top N
- Cache Hit Ratio 기준 Bottom N
- Utility 기준 Top N
- Request Count 기준 Top N

### 4. 시각화 (6개 그래프)

1. **Cache Hit Ratio by Content**: 컨텐츠 ID별 캐시 히트 비율
2. **Cache Hit Ratio Distribution**: 캐시 히트 비율 분포 히스토그램
3. **Utility by Content**: 컨텐츠 ID별 유틸리티
4. **Utility Distribution**: 유틸리티 분포 히스토그램
5. **Request Count by Content**: 컨텐츠 ID별 요청 횟수
6. **Hit Ratio vs Request Count**: 요청 횟수와 히트 비율의 상관관계 (유틸리티로 색상 구분)

## 출력 파일

- **그래프**: `{input_filename}_analysis.png`
- **CSV**: `{input_filename}_data.csv`

예시:
- 입력: `results_dehghan_lru_fig_5_mu.npz`
- 출력: 
  - `results_dehghan_lru_fig_5_mu_analysis.png`
  - `results_dehghan_lru_fig_5_mu_data.csv`

## 예제 워크플로우

```bash
# 1. 실험 실행
source .venv/bin/activate
python experiments/experiment0/dehghan_lru/main.py

# 2. 결과 분석 (빠른 확인)
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --no-plot

# 3. 상세 시각화 및 내보내기
python analyze_npz.py results_dehghan_lru_fig_5_mu.npz --top 100 --save-plots --export-csv

# 4. CSV 파일 확인
head -n 20 results_dehghan_lru_fig_5_mu_data.csv
```

## NPZ 파일 구조

도구가 기대하는 NPZ 파일의 키:

- `is_`: 컨텐츠 ID 배열 (int32)
- `hit_probs`: 컨텐츠별 캐시 히트 비율 (float64)
- `hit_probs_utility`: 컨텐츠별 유틸리티 (float64)
- `request_counts`: 컨텐츠별 요청 횟수 (int32)
- `hit_counts`: 컨텐츠별 캐시 히트 횟수 (int32)
- `mean_cache_hit_ratio`: 평균 캐시 히트 비율 (float64 스칼라)
- `total_utility`: 총 유틸리티 (float64 스칼라)

## 문제 해결

### 빈 데이터 파일
```
Cache Hit Ratio Statistics: No data available (empty array)
```
→ 실험이 제대로 실행되지 않았거나 데이터가 저장되지 않았습니다. `main.py`를 다시 실행하세요.

### 키가 없음
```
Required data not available for content analysis.
```
→ NPZ 파일이 잘못된 형식입니다. `experiment0_callbacks.py`가 올바르게 설정되었는지 확인하세요.

## 참고

- 이 도구는 `experiment0_callbacks.py`가 생성하는 NPZ 파일 형식과 호환됩니다
- `plot_results2.py`와 같은 키 이름을 사용합니다 (`hit_probs`, `hit_probs_utility`)

