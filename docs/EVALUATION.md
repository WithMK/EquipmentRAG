# Retrieval 품질 평가

[Phase 7 검색·근거 평가](PHASE7_QUALITY.md)에서 검색 방식 비교, 압축 후 필수 근거 확인, 답변 인용 검사와 회귀 평가를 실행할 수 있습니다.

Phase 19 평가 기능은 정답으로 기대하는 Source가 검색 결과 상위 K개 안에 들어오는지
측정합니다. LLM 답변 문장을 평가하는 기능이 아니므로 LLM Server를 실행하지 않아도
됩니다. Embedding 모델과 이미 생성된 ChromaDB Index는 필요합니다.

## Dataset 형식

Dataset은 한 줄에 하나의 JSON Object를 기록하는 UTF-8 JSONL 파일입니다.

```json
{"id":"loader-vacuum","query":"Loader Vacuum 알람 복구 절차","source_type":"document","top_k":5,"filters":{"document":{"unit":"Loader"}},"expected":[{"file_name":"LoaderManual.pdf","section":"Vacuum Alarm Recovery","revision":"Rev.3"}]}
```

필수 Field:

- `id`: Case를 식별하는 고유 이름
- `query`: 실제 사용자가 입력할 질문
- `expected`: 하나 이상의 기대 Source Matcher

선택 Field:

- `source_type`: `code`, `document`, `all`. 기본값은 `all`
- `top_k`: Case별 검색 개수
- `filters`: Local API와 동일한 Code/Document Metadata Filter

기대 Source Matcher는 지정한 모든 Field가 일치할 때 정답으로 판정합니다. 문자열은
대소문자를 구분하지 않는 정확 일치이며 `relative_path`는 `\`와 `/`를 동일하게
취급합니다.

지원 Matcher:

```text
record_id, source_type, file_name, relative_path,
class_name, method_name,
document_type, revision, document_status,
section, subsection, page, slide, sheet, cell_range
```

처음에는 File과 Method 또는 File과 Section처럼 안정적인 Metadata 두세 개만
사용하는 것이 좋습니다. `record_id`는 Chunking 설정 변경으로 달라질 수 있으므로
장기 회귀 Dataset에서는 신중하게 사용합니다.

Repository의 `examples/evaluation.sample.jsonl`은 형식 예시이며 실제 File 이름과
Section을 폐쇄망 자료에 맞게 변경해야 합니다. 실제 설비 정보가 들어간 평가 Dataset은
GitHub에 Push하지 않습니다.

## 실행

```powershell
python -m app evaluate `
  --config config\config.local.yaml `
  --dataset D:\EquipmentData\evaluation\retrieval.jsonl `
  --top-k 5
```

JSON 결과도 별도 보관할 수 있습니다.

```powershell
python -m app evaluate `
  --config config\config.local.yaml `
  --dataset D:\EquipmentData\evaluation\retrieval.jsonl `
  --json `
  --output D:\EquipmentData\evaluation\results\baseline.json
```

## Metric

- `Hit@K`: Case별로 기대 Source가 하나라도 검색된 비율
- `Recall@K`: 전체 기대 Source 중 상위 K개에서 찾은 비율
- `MRR`: 각 Case에서 첫 정답 Source 순위의 역수 평균

Case마다 `top_k`가 다를 수 있으므로 결과에는 실제 사용한 K가 함께 기록됩니다.
세 Metric 모두 0에서 1 사이이며 높을수록 좋습니다.

## 품질 기준 적용

최소 품질 기준을 지정하면 하나라도 미달할 때 Process Exit Code가 `1`이 됩니다.

```powershell
python -m app evaluate `
  --config config\config.local.yaml `
  --dataset D:\EquipmentData\evaluation\retrieval.jsonl `
  --min-hit-rate 0.90 `
  --min-recall 0.80 `
  --min-mrr 0.70
```

모델이나 Chunking 설정을 변경하기 전에 Baseline 결과를 저장하고, 변경 후 같은
Dataset으로 다시 측정합니다. 실제 설비 자료가 없는 외부 GitHub CI에서는 단위 테스트만
실행하고 실제 품질 평가는 폐쇄망에서 수행합니다.

## Dataset 작성 원칙

- 실제 작업자가 자주 묻는 질문을 사용
- Alarm, IO, Sequence, Interlock, 복구 절차를 균형 있게 포함
- 코드 전용, 문서 전용, 통합 질문을 분리
- 최신 문서와 명시적 과거 Revision 질문을 모두 포함
- 검색 결과를 사람이 검토한 후 기대 Source로 등록
- 같은 의미의 한국어·영어·약어 질문을 포함
- Dataset 변경 이력과 평가에 사용한 Index/Model Version을 별도로 기록

## Phase R0

[전체 설계와 단계별 승인 조건](DOCUMENT_RAG_PLAN.md)에서 정한 기준선을 남긴다.
저장소 루트에서 Python 3.12와 프로젝트 의존성을 준비한다. 모든 명령은 로컬에서 실행한다.

### 1. 모델 없이 합성 자료 확인

```powershell
$cfg = 'examples/r0/config/hybrid.yaml'
$set = 'examples/r0/cases.jsonl'
python -m app baseline --config $cfg --dataset $set --output data/evaluation/lab-inputs.json
python -m examples.r0.fts_baseline
```

첫 명령은 코드 8개·문서 10개·충돌 0개 그룹을 확인한다. 두 번째 명령은
임시 디렉터리에서 기존 파서와 색인기를 이용해 SQLite FTS5만 평가한다.
벡터는 저장하거나 채점하지 않는다. 유형별 순위의 역수를 기준으로 병합하고
동점이면 코드를 먼저 둔다. 제품의 하이브리드 순위 융합과는 별도 시험이다.

| K | 한 근거 이상 적중 | 기대 근거 회수 | 전체 근거 확보 | MRR |
|---|---|---|---|---|
| 1 | 20/26 | 20/34 | 12/26 | 0.769 |
| 3 | 20/26 | 28/34 | 20/26 | 0.769 |
| 5 | 20/26 | 28/34 | 20/26 | 0.769 |

코드 8건, 한국어 표현 변형 8건, 복합 8건, 명시적 구판 2건이다.
상위 5개에서 누락된 lab-02·08·11·14·20·23은 모두 문서 표현 변형이다.
예를 들어 ‘진공이 잡히지 않을 때 점검 기록’은 ‘로더 진공 감지 실패’를 놓친다.
이 값은 rc.4의 합성 기준선이며 실제 설비 정확도로 해석하지 않는다.
검색 개선 시 질문과 정답을 고정하고 이전에 놓친 ID와 새로 틀린 ID를 함께 검토한다.

### 2. 사내 입력 목록과 충돌 확인

```powershell
$cfg = 'D:/RagLab/config/site.yaml'
$set = 'D:/RagLab/evaluation/approved.jsonl'
$run = 'D:/RagLab/results/run-001'
python -m app baseline --config $cfg --dataset $set --hash-models --output "$run/inputs.json"
if ($LASTEXITCODE -ne 0) { throw '입력 목록과 충돌을 확인하세요.' }
```

- baseline은 색인 DB와 상태 JSON을 열지 않는다. 파일 목록은 원본 해시, 상대 경로,
  문서의 보조 메타데이터 지문과 개정·현행 상태를 포함한다. 질문과 필터 형식을 검증하지만
  정답이 실제로 존재하는지는 검색 평가와 담당자 검수로 확인한다.
- --source-type은 code, document, all 중 선택한다. 기본 all은 코드와 활성화한 문서 폴더를
  스캔한다. 문서 전용 환경은 document를 지정한다. --dataset은 선택 사항이다.
  --json은 전체 목록을 표준 출력으로 보낸다. --output은 기존 파일을 덮어쓰지 않는다.
- 종료 코드 0은 선택한 입력이 있고 현재 파일 간 충돌을 발견하지 못했다는 뜻이다.
  1은 충돌 또는 전체 입력 0건, 2는 잘못된 설정·읽기 실패·출력 실패 등이다.
  한 종류의 입력만 있어도 all은 0일 수 있으므로 counts를 확인한다.
  이전 소유자, 관리형 업로드와 실제 색인 유실은 R1 대조 범위다.
- settings_sha256은 해석된 검색·파싱·저장 설정과 경로를 포함한다. 모델의 폴더 존재 여부가
  로딩 성공을 의미하지 않는다. --hash-models는 모델 파일 내용을 순차적으로 읽어
  상대 경로별 해시 목록의 지문을 기록한다. 대용량 모델에서는 시간이 추가로 든다.
  dataset_sha256은 파싱된 질문과 정답·필터의 순서 있는 목록에 대한 지문이며
  inputs.json의 dataset.sha256과 대조할 수 있다.
- 원본 변경과 게시를 멈춘 승인 사본에서 실행한다. 작업자·장비·Git 커밋·모델 버전과
  색인 세대를 별도로 기록한다. 원문 내용을 생략한 보고서도 파일명과 대상 정보는 포함하므로
  폐쇄망의 접근 제한 폴더에만 저장한다. Git 제외 규칙은 접근 통제를 대체하지 않는다.

### 3. 같은 색인으로 검색 모드 비교

운영 경로를 쓰지 않는다. 위 설정의 코드·문서 원본은 승인된 복사본으로 지정하고
chromadb.path와 search.lexical_path는 모두 새로운 시험 경로로 설정한다.
문서 색인 활성화와 sqlite_fts5 백엔드, 로컬 임베딩 모델을 확인한다.
합성 자료로 시험할 때는 examples/r0 전체를 별도 폴더에 복사하고
config/hybrid.yaml의 embedding.model_path를 수정한다.
아래 index는 시험 DB를 생성하며 evaluate는 기존 저장소를 연다.

```powershell
python -m app index --config $cfg --source-type all
if ($LASTEXITCODE -ne 0) { throw '시험 색인 실패' }
foreach ($mode in @('semantic', 'hybrid')) {
    python -m app evaluate --config $cfg --dataset $set --top-k 5 `
      --search-mode $mode --summary-only --output "$run/$mode.json"
    if ($LASTEXITCODE -ne 0) { throw "평가 실패 $mode" }
}
```

- --summary-only는 질문·경로·검색 결과 상세를 제외하고 JSON을 출력·저장한다.
  문항 ID는 남으므로 익명 ID를 쓴다. 기존 evaluate의 --output은 덮어쓰므로 매번
  별도의 실행 폴더를 사용한다. 상세 오답 분석은 제한된 환경에서 --json으로 실행한다.
- Complete@K는 모든 기대 조건을 충족한 질문 비율이다. --min-complete-rate로
  전체 기준을 지정하면 미달 시 종료 코드 1을 반환한다. missed_ids는 적중 0건,
  partial_ids는 일부 근거만 확보한 질문이다. by_source_type에서 유형별 비율을 본다.
  한 결과가 여러 기대 조건을 충족할 수 있으므로 복합 질문에는 서로 구분되는
  source_type과 파일·위치를 명시한다. R3의 90% 복합 기준은 복합 질문만 별도 채점한다.
- top_k_values로 실제 K를 확인한다. 각 문항의 top_k가 CLI보다 우선한다.
  모드 비교 시 모델·후보 배수·재정렬 설정과 원본은 고정한다.
  추가로 잘못 끼어든 근거와 보류·인용 정확도는 자동 양성 지표만으로 판정할 수 없다.

### 4. 현장 100문항 수집과 승인

[수집 양식](../examples/r0/field-template.csv)을 사내 전용 위치에 복사한다.
설비 담당자가 알람·식별자 20, 한국어 증상 20, C# 조건 15, 코드와 문서 복합 15,
표·슬라이드·PDF 위치 10, 근거 없음·권한·개정 충돌 20건을 검수한다.
같은 문서와 표현 변형은 한 그룹으로 묶어 개발용과 최종 평가용을 분리한다.
해당 CSV는 검수 대장이며 evaluate 입력에는 위 JSONL 규격을 사용한다.

정답이 있는 80건은 실제 검색 결과의 위치와 개정을 확인해 JSONL로 옮긴다.
나머지 20건은 [수동 점검 예시](../examples/r0/manual-checks.md)를 참고해 별도 기록한다.
기대 근거가 없는 문항을 임의의 정답으로 채우지 않는다. R0 현장 완료에는
승인된 질문, 입력 지문, 두 모드의 결과, 실패 목록과 담당자 검토 기록이 필요하다.

## Phase R3

### 설비 검색 적용

기존 기본 모드는 semantic이다. R3의 FTS 검색과 순위 결합을 사용하려면 시험 설정의
search 항목을 아래와 같이 맞춘다. 기존 lexical_path는 검증한 색인의 경로를 유지한다.
R1 발행 세대에서는 발행된 lexical.db를 사용한다. R3의 질의 처리만 적용할 때는
기존 FTS 스키마나 원문을 변경하지 않는다. FTS가 없는 설비는 먼저 별도 시험 색인을 준비한다.

```yaml
search:
  top_k: 5
  mode: hybrid
  lexical_backend: sqlite_fts5
  lexical_path: ./data/lexical/equipment_fts.db
  exact_match_enabled: true
  candidate_multiplier: 4
  term_aliases:
    VAC: [진공, vacuum]
    원점: [home]
```

- 알람은 영문과 숫자의 경계를 확인한다. E-024는, E024, W-102의 등을 인식하며
  E-024와 E-0240을 구분한다. 알람이 명시되면 FTS 후보는 해당 번호 중심으로 모은다.
  Chroma의 부분 문자열 결과는 완전한 식별자와 대조한 뒤 정확 일치 점수를 부여한다.
- CheckVacuum에서, Loader.WaitForHome()처럼 한글과 기호가 붙은 함수명도 추출한다.
  한국어 검색에서는 원래 단어를 남기고 조사 제거 후보와 자주 쓰이는 조사 형태도 찾는다.
  임의의 앞부분만 일치시키지 않는다. 한 질의에서 FTS 용어는 96개, 정확 일치 용어는 8개까지다.
- term_aliases는 승인한 용어에 한해 한 방향으로 한 번만 확장한다. 기본값은 빈 사전이다.
  키 최대 256개, 키당 값 1~8개, 질의당 추가 용어 최대 32개다. 각 용어는 한글·영문·밑줄
  2~48자로 지정한다. 알람 번호와 수치는 등록하지 않는다. 검색 설정은 서버를 다시 시작해 반영한다.
  사전은 인스턴스 내 공통으로 적용하므로 자료 범위별 의미가 다르면 설정과 서비스를 분리한다.
  필터·임베딩 입력·생성 질문은 유지한다. 평가 요약에는 약어 개수와 지문만 남긴다.
- 코드·문서별로 각 검색 채널의 순위를 따로 계산하고 자료형과 record_id를 함께 사용한다.
  최종 후보가 한 종류로만 채워진 경우 K가 2 이상이면 다른 유형의 근거를 확인한다.
  알람 번호가 일치하거나, 일반 질의에서는 정확 일치 또는 어휘 검색 근거가 있는 경우에만
  마지막 자리를 배정한다. 여러 알람을 찾는 경우 하나뿐인 근거를 밀어내지 않는다.
  최종 선별 후 인용 번호를 다시 붙인다. [R2 읽기 권한](READ_ACCESS.md)은 그대로 적용한다.

### 고정 문항 비교

아래 두 명령은 같은 문항·파서·임시 FTS5 색인을 사용한다. 첫 실행은 R0 질의 규칙,
두 번째 실행은 R3 질의 규칙이다. 외부 모델과 현장 약어 사전은 사용하지 않는다.

```powershell
python -m examples.r0.fts_baseline
python -m examples.r0.fts_baseline --equipment-terms
```

| 합성 문항 26개, K=5 | R0 | R3 | 목표 |
|---|---:|---:|---:|
| Hit@5 | 20/26 (76.9%) | 25/26 (96.2%) | 95% |
| Recall@5 | 28/34 (82.4%) | 33/34 (97.1%) | 90% |
| 코드·문서 복합 Complete@5 | 8/8 | 8/8 | 90% |
| 문서 전용 Hit@5 | 4/10 | 9/10 | 별도 관찰 |

문항 지문은 `e1298f4806bb5149d6c3b99b49344eb3a6c174ef884cb2e447cdb8c22a3c8151`이다.
lab-02·08·14·20·23을 회복했고 새 누락은 없었다. lab-11의 “제품이 떨어지지 않는 경우”와
“흡착 해제 지연”은 일치 용어가 없다. 다른 원인도 가능한 증상이라 자동 치환하지 않는다.
현장에서는 유닛과 알람 코드를 추가하고, 검수된 약어 및 로컬 임베딩으로 별도 비교한다.

### 운영 후보 평가

위 3절에서 준비한 시험 색인과 승인된 문항으로 실행한다. 코드와 문서가 모두 필요한 문항은
expected 배열에 source_type이 code인 조건과 document인 조건을 각각 명시한다.
source_type이 all이어도 기대 근거가 한 유형뿐이면 복합 평가에서 제외된다.
복합 문항이 없을 때 mixed_complete_rate는 null이며 양수 기준을 지정한 실행은 실패한다.

```powershell
python -m app evaluate --config $cfg --dataset $set --search-mode hybrid --top-k 5 `
  --min-hit-rate 0.95 --min-recall 0.90 --min-mixed-complete-rate 0.90 `
  --summary-only --output "$run/r3.json"
if ($LASTEXITCODE -ne 0) { throw 'R3 검색 평가 기준 미달 또는 실행 오류' }
```

top_k_values가 [5]인지, mixed_case_count가 검수한 문항 수와 같은지 확인한다.
합성 시험에는 명시적인 구판 검색 2개가 포함된다. 이 시험은 격리된 관리자용 색인에서
실행하고, 사용자 경로의 구판·다른 설비 차단은 별도의 음성 시험으로 확인한다.
합성 검색 점수로 현장 답변 정확도나 운전 적합성을 판단하지 않는다.
