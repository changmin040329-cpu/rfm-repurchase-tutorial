# Does RFM Really Predict the Future? — 공통 코드

AI데이터분석및실습 기말 튜토리얼 프로젝트. 이 폴더는 팀 세 명이 함께 쓰는 **공통 기반(0~3단계)** 이다.

## 폴더 구조

```
rfm_utils.py                      공용 함수 (정제, 기준일 분할, 점수 형식, lift@k)
tests/test_rfm_utils.py           누수·형식 테스트 (데이터 다운로드 없이 실행)
notebooks/00_common_pipeline.ipynb 공통 파이프라인 실행과 점검
notebooks/A_eda_evaluation.ipynb   A: 정제 보고서, EDA, 평가 틀
notebooks/B_rule_rfm_tests.ipynb   B: 규칙 기반 RFM, H1·H2, K-means
notebooks/C_ml_bgnbd.ipynb         C: ML 예측, H3, BG/NBD
notebooks/final_tutorial.ipynb       제출용 글의 뼈대 (7개 장, 장마다 담당 표기). A가 조립한다
outputs/                           B·C가 저장한 점수 파일 scores_<method>.csv (커밋한다)
(ru.evaluate_scores: 모든 방법이 같이 쓰는 평가 함수 AUC·PR-AUC·lift@10·capture@10)
requirements.txt                  라이브러리 버전 (Python 3.10~3.12 권장)
data/                             원본 데이터 (자동 다운로드, 저장소에는 올리지 않음)
```

> 처음이라면 [KICKOFF.md](KICKOFF.md)부터 읽는다 (역할, 일정, 확정 사항).
> `outputs/`의 CSV는 시작 노트북이 만든 **예시 결과**다. B·C가 모델을 바꾸면 노트북 마지막 셀을 다시 실행해 덮어쓴다.

## 처음 시작하기

맥·윈도우별 상세 안내와 막혔을 때 해결표는 [SETUP.md](SETUP.md)에 있다. 아래는 요약이다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
jupyter notebook notebooks/00_common_pipeline.ipynb   # jupyter가 없으면 pip install notebook
```

첫 실행에서 UCI Online Retail II(약 46MB)를 `data/`에 내려받고 gzip CSV로 캐시한다. 원본의 라이선스와 재배포 조건은 UCI 페이지에서 직접 확인한다.

## 자기 노트북에서 시작하는 법 (A·B·C 공통)

```python
import sys; sys.path.insert(0, "..")
import rfm_utils as ru

inv  = ru.invoice_table(ru.clean_transactions(ru.load_raw())[0])
data = ru.make_dataset(inv, ru.SNAPSHOTS["S2"])      # 고객 1행: R, F, M, ..., repurchase
ru.assert_no_leakage(inv, data, ru.SNAPSHOTS["S2"])  # 새 데이터셋을 만들 때마다 호출
```

## 노트북을 커밋할 때

노트북은 출력(그림·표)이 들어 있어 파일이 커지고 변경 내용(diff)이 지저분해진다. 처음 한 번만 아래를 실행하면 커밋할 때 출력이 자동으로 지워진다 (자기 컴퓨터의 저장소 안에서).

```bash
pip install nbstripout && nbstripout --install
```

`final_tutorial.ipynb`를 HTML로 변환할 때는 변환 직전에 `Restart & Run All`로 출력을 다시 만든다.

## 브랜치 전략 (GitHub Flow)

`main`은 보호되어 있어 직접 push할 수 없고, 항상 "실행되는 상태"를 유지한다. 작업 하나(작은 기능, 한 절)마다 브랜치를 새로 만들고, 끝나면 Pull Request로 합친 뒤 **삭제**한다. 작업용 브랜치는 보호되지 않으니 자유롭게 push한다.

| 접두어 | 용도 | 예시 |
|---|---|---|
| `a/` `b/` `c/` | 담당 역할의 작업 | `a/eda-plots`, `b/segment-rules`, `c/logistic-cv` |
| `utils/` | `rfm_utils.py` 수정 | `utils/drop-postage` |
| `docs/` | 문서만 | `docs/readme-notes` |
| `final/` | 최종 글 조립 | `final/assemble-ch3` |

```bash
git checkout main && git pull          # 작업 전에 항상 최신 main으로
git checkout -b b/segment-rules        # 새 브랜치
# ... 작업하고 커밋 ...
git push -u origin b/segment-rules     # GitHub에서 Pull Request 만들기
```

- 브랜치 수명은 **길어도 2~3일**. 오래 두면 `main`과 달라져 합칠 때 충돌한다. 사람마다 긴 브랜치 하나를 쓰지 않는다.
- Pull Request는 다른 팀원 **1명이 승인(Approve)**하면 병합한다. 병합은 **Squash and merge**, 병합 후 **Delete branch**.
- 커밋 메시지는 `A:`, `B:`, `C:` 접두어로 누가 했는지 보이게 한다.

**충돌이 나기 쉬운 파일**

| 파일 | 대응 |
|---|---|
| 각자 노트북 | 자기 노트북만 수정한다 |
| `rfm_utils.py`, `requirements.txt` | `utils/` 브랜치로 수정하고 단톡방에 알린 뒤 빨리 합친다 |
| `outputs/*.csv` | 방법마다 파일이 다르므로(`scores_<method>.csv`) 자기 파일만 덮어쓴다 |
| `final_tutorial.ipynb` | **A만 수정한다.** B·C는 자기 노트북에서 완성한 뒤 A에게 알린다 |

**시기별 규칙:** ~12/13 위 흐름대로 작업 · 12/13 배포 초안을 `main`에 두고 Pages 켜기 · 12/17 이후 새 분석 금지, 오류·문장 수정만 · 12/21 `main`의 마지막 상태가 제출물.

## 결과 넘기기

B·C는 노트북 마지막 셀에서 `ru.save_score_frame(점수프레임, "방법이름")`으로 `outputs/scores_<방법이름>.csv`를 저장하고 커밋한다. A는 `ru.load_score_frames()`로 모두 읽어 같은 표에서 비교한다. 최종 글은 `final_tutorial.ipynb`에서 조립해 `jupyter nbconvert --to html`로 변환한다.

## 팀 약속 (바꾸지 않는다)

1. **누수 금지.** 특징은 기준일 *이전* 주문만, 정답은 기준일 *이후 90일*(`[기준일, 기준일+90일)`)만 쓴다.
2. **기준일은 `ru.SNAPSHOTS`.** S1=2011-03-01, S2=2011-06-01, S3=2011-09-01. 예측 모델은 S1 학습, S2 검증, S3 테스트.
3. **점수 형식.** 모든 방법은 `ru.to_score_frame(...)`으로 `(customer_id, snapshot, method, score)`를 낸다. 점수가 높을수록 재구매 가능성이 높다. 규칙 기반 세그먼트는 숫자 점수로 바꿔서 낸다.
4. **기준선.** `ru.baseline_recency_score(data)`("최근에 샀는가"만)보다 나아야 의미가 있다.
5. **공용 함수를 고칠 때는** `rfm_utils.py`만 고치고 `python -m pytest -q`를 통과시킨 뒤 단톡방에 알린다.
6. **라이브러리를 추가할 때는** `requirements.txt`에 버전과 함께 적는다. 랜덤 시드는 `ru.SEED`.

## 확정된 결정

- 완전 중복 행(약 3%)은 **지운다** (2026-11-17 확정, `clean_transactions`의 기본값). 같은 상품을 같은 시각에 여러 번 담은 정상 주문이 섞였을 가능성은 본문의 한계로 적는다.

- **용어: "소비자"가 아니라 "거래처 고객"** (2026-11-24, 팀 피드백 반영). Online Retail II는 도매 성격이다 (주문 중앙값 303파운드, 상품 한 줄 수량 중앙값 6개·상위 1% 144개 이상). 글과 코드 주석에서 소비자 재구매라고 쓰지 않고, 결론도 "거래처 관리(재주문 유도)"로 쓴다.
- **BG/NBD는 "가정 점검" 도전 파트.** 구매 간격 변동계수(CV) 중앙값이 0.75로 포아송(약 1)보다 규칙적이라 무작위 구매 가정이 일부 깨진다. 이 모델의 결과는 "가정이 깨진 상태에서 얼마나 버티는가"로 해석한다.
- 위 세 항목은 2026-11-24에 확정했다.
- 데이터셋은 바꾸지 않는다 (B2C 후보는 표본·재구매율·날짜 문제로 부적합, 공통 코드 재작성 비용).

- **상품이 아닌 항목은 지운다** (2026-11-26 확정, `clean_transactions`의 기본값, 목록은 `ru.NON_PRODUCT_CODES`). 우편 요금(POST, DOT, C2), 수작업 입력(M), 조정·할인·수수료·테스트 행이다. 합쳐서 정제 행의 약 0.37%(2,915행), 매출의 약 1.8%이고, 이런 항목만으로 된 주문(예: 우편 요금만 청구)은 주문·재구매로 세지 않는다. M은 실제 상품 판매일 수도 있지만 무엇을 샀는지 알 수 없어 뺐고, 본문의 한계에 적는다.

## 열려 있는 결정

- 작성 언어와 라이선스 확인
