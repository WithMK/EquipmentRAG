# Phase 7 · 검색부터 답변까지 근거가 유지되는지 평가하기

`python -m app quality`는 같은 질문에서 **검색된 근거**, **Agent에 전달된 근거**, **답변이 인용한 근거**를 구분합니다. 기본 실행은 LLM을 호출하지 않습니다. 기존 [evaluate와 R0·R3 기준선](EVALUATION.md)도 계속 사용할 수 있습니다.

## 1. 현장 자료 없이 동작 확인

저장소 루트에서 Python 3.12와 기존 의존성을 사용합니다. [모의 문항 12개](../examples/phase7/cases.jsonl)와 [임시 자료 생성기](../examples/phase7/demo.py)를 제공합니다. 실행할 때마다 임시 경로에 문서 세 폴더와 C# 소스, FTS5 색인을 만들고 종료 시 정리합니다. 모델 로딩과 벡터 채점은 생략합니다.

```powershell
python -m examples.phase7.demo --no-compression
python -m examples.phase7.demo
python -m examples.phase7.demo --max-tokens 300
```

| 실험 | 전달된 필수 근거 | 전달당 평균 추정 토큰 | 실패 문항 |
| --- | --- | --- | --- |
| 압축 끔, 4,000 | 16/16 | 408.9 | 없음 |
| 압축 켬, 4,000 | 16/16 | 373.6 | 없음 |
| 압축 켬, 300 | 10/16 | 214.1 | q02~q06 |

마지막 명령은 의도적으로 종료 코드 1을 반환합니다. 검색된 근거 16개 중 복합 질문에서 6개가 빠집니다. 예를 들어 q03은 장착 목록과 매뉴얼이 모두 있어야 온전한 근거가 됩니다. 모의 자료에는 임의의 알람, 결정 사유, 형번과 수치가 포함됩니다. 이 결과는 평가 기능을 시험한 값이며 현장 정확도나 권장 예산을 의미하지 않습니다.

### Phase 7.3 식별자 시험

[식별자 12문항](../examples/phase7/identifiers.jsonl)은 기존 12문항과 별도로 실행합니다. 유사 축과 옵션 형번, 검토본과 구개정, 없는 매뉴얼, 입출력 구분, 복수 신호, 알람 앞자리 혼동을 시험합니다. 두 명령 모두 임시 자료만 사용합니다. 두 번째 명령은 설정에서 모델과 검색 설정을 가져와 실제 BGE-M3와 KURE Nano를 로딩합니다. 사용자 문서와 운영 색인은 열지 않습니다.

```powershell
python -m examples.phase7.demo --identifiers
python -m examples.phase7.kure --config ..\config\runtime.yaml --reranker nano --identifiers
```

`--identifiers`를 빼면 기존 문항으로 시험합니다. 두 번째 명령에 `--require-gpu`를 추가하면 **두 모델 모두** GPU에서 실행됐는지 검사합니다. Nano를 CPU에 명시적으로 배치했으면 이 옵션을 생략하고 보고서에서 각 모델의 `device`, `load_count`, `fallback`을 확인하세요.

## 2. 사내 승인 문항 작성

[현장 검수 양식](../examples/r0/field-template.csv)으로 질문, 실제 근거와 위치를 확인한 뒤 UTF-8 JSONL에 한 줄씩 저장합니다. 자료와 평가 결과는 사내 전용 폴더에서 관리합니다. 실제 업무 중 놓친 질문을 추가하고, 같은 사안의 표현 변형은 개발용과 최종 검수용 한쪽에만 둡니다.

```jsonl
{"id":"T01","query":"PreAlign에서 Table로 몇 개씩 이송하나?","expected":[{"domain":"equipment","document_id":"TRIM-SEQ","revision":"v2.9","contains":"1개씩 이송"}],"forbidden":[{"document_id":"TRIM-SEQ","revision":"v3.0"}],"answer_contains":["1개씩"]}
{"id":"T02","query":"진공 감지 실패 E-731 처리","expected":[{"domain":"code","method_name":"CheckVacuum"},{"domain":"equipment","contains":"E-731"}]}
{"id":"T03","query":"E-7310","status":"NO_EVIDENCE","forbidden":[{"contains":"E-731"}]}
```

| 필드 | 작성 방법 |
| --- | --- |
| id, query | 익명 고유 ID와 질문. 보고서에는 ID가 남습니다. |
| source_type, filters, top_k | 기본 all, API와 동일한 필터, 기본 K=5. 문항별 K가 명령행보다 우선합니다. |
| expected | 필요한 근거를 배열로 작성합니다. 한 항목에 적은 조건은 하나의 출처가 모두 충족해야 합니다. 한 출처가 여러 항목에 일치할 수 있어 복합 질문은 서로 다른 문서 ID나 메서드를 명시합니다. |
| contains | 해당 근거 본문에 남아야 할 문구입니다. 연속 공백·영문 대소문자를 정규화하고 숫자·식별자 경계를 확인합니다. 메타데이터만 쓰면 문구 손실을 판별할 수 없습니다. |
| forbidden | 상위 K의 승인된 검색 결과에 들어가면 안 되는 근거입니다. 이후 선별에서 빠져도 실패합니다. |
| status | 기본 SUCCESS. 보류 문항은 NO_EVIDENCE, INSUFFICIENT_EVIDENCE, REVISION_CONFLICT, VALUE_CONFLICT 중 실제 기대 상태를 정하고 expected를 생략합니다. |
| warnings | 기본 빈 배열. [Phase 6 경고](KNOWLEDGE_DOMAINS.md) 목록과 정확히 비교합니다. 경고가 예상되는 문항도 반환될 근거는 명시합니다. |
| answer_contains, answer_excludes | 선택 답변 평가에서 각각 모두 포함하거나 모두 제외해야 하는 문구 배열입니다. |

`expected`와 `forbidden`에는 [기존 출처 조건](EVALUATION.md)에 더해 domain, document_id, unit, equipment, project, repository, manufacturer, model_number, author, created_date를 사용할 수 있습니다. 전체 형번은 `model_number`를 지정합니다. 날짜와 개정은 문자열로 적습니다.

이력은 로컬 전용입니다. `status`를 `HISTORICAL_REFERENCE`로 두고 문서 유형과 `filters.document.document_id`, `revision`을 명시합니다. 보호 모드에서는 이전 판을 요청하는 문항을 분리합니다. 읽기 권한 위반, 잘못된 필터, 색인 장애는 실행 오류로 처리합니다. 근거 부족을 정확히 판별한 문항으로 채점하지 않습니다.

## 3. 같은 색인에서 검색 방식 비교

[검증을 마친 시험 색인](INDEX_INTEGRITY.md)과 설정을 사용합니다. 갱신 중인 운영 DB를 피하고 원본, 모델, 세대, 장비와 프로그램 버전을 기록합니다. Chunk 크기·겹침 또는 임베딩 모델을 바꾸면 별도 색인을 만들어 같은 문항으로 비교합니다.

```powershell
$cfg = 'D:/RagLab/config/site.yaml'
$set = 'D:/RagLab/evaluation/approved.jsonl'
$out = 'D:/RagLab/results'
python -m app quality --config $cfg --dataset $set --modes lexical semantic hybrid `
  --warmup --top-k 5 --max-tokens 4000 --no-compression --table `
  --output "$out/before.json"
```

- `configured`가 기본이며 설정 파일의 검색 방식을 사용합니다. `lexical`은 SQLite FTS5, `semantic`은 벡터, `hybrid`는 벡터와 FTS5를 사용합니다. 세 비교 모드는 재정렬 모델을 끕니다. `reranked`는 hybrid에 설정된 로컬 재정렬 모델을 추가합니다. 해당 모델을 준비한 경우 비교 목록 양쪽에 추가합니다.
- `--warmup`은 각 검색 모드에서 자료형별 첫 문항을 한 번 더 실행하며 이 요청은 지연 시간에서 제외합니다. 한 모드 안에서 모델을 공유합니다.
- 보호 모드에서는 모든 명령에 기존 `read_access`의 환경변수 이름을 `--reader-env EQUIPMENT_RAG_API_KEY`와 같이 지정합니다. 읽기 키 값은 명령행이나 문항에 쓰지 않습니다. 실제 API와 같은 승인 조건을 적용합니다.
- `--table`은 비교표와 실패 ID를 출력합니다. 기본은 JSON 요약이고 `--details`는 문항별 결과도 출력합니다. `--output`은 기존 파일을 덮어쓰지 않고 새 JSON 상세 보고서를 만듭니다. 질문, 원문, 생성 답변, 파일 경로, 키 값은 보고서에 기록하지 않습니다.

## 4. 예산과 회귀 확인

```powershell
python -m app quality --config $cfg --dataset $set --modes lexical semantic hybrid `
  --warmup --top-k 5 --max-sources 8 --max-chars 12000 --max-tokens 4000 `
  --baseline "$out/before.json" --fail-on-regression --table `
  --output "$out/after.json"
```

`--baseline`은 이전 **quality 상세 보고서**를 읽습니다. 같은 문항 지문, 읽기 범위, 답변 평가 여부, 모드 이름과 문항별 K를 요구합니다. 모델·색인 세대·예산의 변경은 허용합니다. 같은 문항의 정답 순위 하락, 검색·전달 근거 손실, 금지 근거 유입과 새 실패 사유를 비교합니다. 다른 문항에서 점수가 올라도 하락 내역은 남습니다.

| 지표 | 산출 기준 |
| --- | --- |
| hit_at_1 / hit_at_k / mrr | 근거가 있는 문항 중 첫 번째 또는 상위 K에 정답이 하나라도 있는 비율과 최초 정답 순위의 역수 평균 |
| recall_at_k / complete_at_k | 전체 필수 근거 중 검색된 비율과 전부 찾은 문항 비율 |
| context_recall / retention | 전달된 근거를 전체 필수 근거 또는 검색에 성공한 근거로 각각 나눈 비율 |
| context_complete / mixed_context_complete | 필수 근거를 모두 전달한 문항 비율. mixed는 서로 다른 영역을 명시한 복합 문항만 집계 |
| hold_pass_rate / forbidden_cases | 기대한 보류 상태와 경고를 충족한 음성 문항 비율 및 금지 근거가 노출된 문항 수 |
| total_token_savings / compression_savings | 전달문을 전체 검색 후보 또는 실제 선택한 원문과 각각 비교한 절감률. 근거가 전달된 양성 문항만 집계 |
| p95_context_ms | 프로세스 내부의 권한 검사, 검색, 선별과 근거 저장까지 소요 시간의 95백분위. HTTP 전송과 LLM 생성 시간 제외 |

비율의 분모가 0이면 JSON에는 null이 표시됩니다. 문항 상세에서 `missing`은 검색 실패, `lost`는 전달 중 손실, `forbidden`은 금지 근거 발견을 나타냅니다. 숫자는 각 조건 배열의 1번부터 시작하는 위치입니다. `ranked_domains`와 `selected_ranks`로 검색 순서와 선별 결과를 대조합니다.

토큰은 Agent API와 동일한 근거 JSON 추정치입니다. Qwen 전체 입력 한도에는 대화 이력, 도구 정의, 시스템 지시와 출력 공간도 필요합니다. 실제 모델에서 1,000·2,000·4,000 등 여러 예산을 비교하고 복합 질문의 필수 근거가 유지되는지 확인합니다.

## 5. 선택 답변 평가와 종료 코드

```powershell
python -m app quality --config $cfg --dataset $set --modes configured `
  --answers --warmup --max-tokens 2000 --table --output "$out/answers.json"
```

`--answers`를 지정하면 설정된 LLM 주소에 질문과 선별된 근거를 전송합니다. 사내 승인된 로컬 주소를 확인합니다. 보호 모드에는 `allow_answer: true`가 필요합니다. 모델에 정답 조건은 보내지 않습니다. 이력·보류·경고 문항은 생성 대상에서 제외합니다. 성공을 기대한 문항에서 경고나 근거 부족으로 호출할 수 없으면 답변 실패입니다.

온도는 0입니다. `--max-tokens`는 검색 근거 예산이고 `--answer-tokens`는 `--answers`의 출력 상한입니다. 출력 기본값은 기존 설정에서 512토큰, [관리형 llama.cpp 설정](PHASE71_RESOURCES.md)에서는 `llm.output_tokens`입니다. 관리형에서는 이 값을 초과해도 설정 한도를 적용합니다. 보고서의 `answer_tokens`가 다르면 이전 답변 평가와의 비교를 차단합니다. 같은 검색 ID로 `/v1/verify-evidence`를 호출하고 모든 필수 근거 인용과 기대·금지 문구를 확인합니다. `answer_pass_rate`는 규칙 통과율입니다. 문맥상 맞는 설명인지와 실제 운전 조건은 담당자가 별도로 검토합니다. 공급자가 사용량을 반환하면 `answer.usage`에서 실제 프롬프트와 출력 토큰을 확인합니다.

종료 코드 0은 실행 완료 및 지정 기준 충족, 1은 기준 미달, 2는 실행 오류입니다. 기준이 없는 실행은 실패 문항이 있어도 보고서를 작성하고 0을 반환합니다. 아래 기준은 도입 초기에 시험할 예시입니다.

```powershell
python -m app quality --config $cfg --dataset $set --warmup --table `
  --min-hit-at-1 0.80 --min-hit-at-k 0.95 --min-context-recall 0.90 `
  --min-retention 0.95 --max-p95-ms 2000
```

`--require-all`은 문항 하나라도 실패하면, `--fail-on-regression`은 이전보다 나빠진 문항이 있으면 1을 반환합니다. `--min-answer-pass-rate`는 `--answers`와 함께 사용합니다. 요구한 지표가 null인 경우 기준을 충족하지 못한 것으로 처리합니다.

## Phase 7.4 · 실패 원인 확인과 공유용 집계

현장 PC의 승인된 문항과 색인으로 실행합니다. 설정과 문항 경로는 실제 위치에 맞춥니다. 평가 프로세스가 모델을 로딩하므로 VRAM 예산이 빠듯하면 실행 중인 검색 서비스를 종료한 뒤 시험하세요. 아래 명령은 LLM을 호출하지 않습니다.

```powershell
python -m app quality --config ..\config\runtime.yaml --dataset ..\eval\field.jsonl --modes hybrid reranked --reranker nano --table --output ..\eval\local-01.json --share-output ..\eval\summary-01.json
```

- `--table`은 실패 유형별 건수와 확인할 항목을 출력합니다. Hybrid와 Reranked를 함께 실행하면 같은 문항의 검색 순위, 필수 근거, 금지 근거와 실패 사유의 변화를 `rerank_comparison`에 기록합니다. 순위가 오르고 근거가 사라지는 경우처럼 한 문항이 개선과 회귀에 함께 나타날 수 있습니다.
- `--output`에는 사내 대조용 문항 ID와 문항별 결과가 있습니다. 재시험에서 `--baseline`으로 사용할 수 있습니다. `--share-output`은 모드별 수치와 정해진 진단 코드별 건수만 기록합니다. 문항 ID, 경로, 질의, 원문, 해시, 개별 실패 설명과 설정을 제외합니다. 공유 전 사내 반출 기준을 확인하세요. 두 파일은 각각 새 경로에 저장하며 덮어쓰지 않습니다.
- `--share-output`과 함께 `--details`나 `--table`을 지정하면 화면에 문항 ID가 표시됩니다. 두 옵션을 생략하면 화면에도 집계만 출력합니다. 기준선 비교에는 내부용 보고서를 사용하세요.

| 진단 코드 | 관찰 결과와 확인 순서 |
| --- | --- |
| `no_candidates`, `target_absent` | 권한과 검색 정책을 적용한 뒤 후보가 비었거나 상위 K개에 필수 근거가 없습니다. 색인 상태와 필터, 질의 표기, 후보 순위를 차례로 확인합니다. |
| `forbidden_source` | 금지 출처가 후보에 들어왔습니다. 해당 문서의 개정과 식별자를 대조합니다. |
| `source_limit`, `character_limit`, `token_limit` | 필수 근거 후보가 각각 출처 수, 문자 수, 토큰 한도에 걸렸습니다. 한 번에 한 설정만 바꿔 재시험합니다. |
| `compression`, `selection` | 선택한 원문에서 필요한 구절이 압축 중 빠졌거나 다른 선택 규칙으로 제외됐습니다. 동일 문항을 압축 없이 대조합니다. |
| `status`, `policy` | 기대 상태나 경고와 실제 결과가 다릅니다. 현행 개정과 적용 근거를 확인합니다. |
| `generation`, `citation` | `--answers` 실행 시 생성 문구, 길이 또는 근거 인용 검사가 실패했습니다. |

`loss_reasons`의 키는 해당 문항 `expected`의 1부터 시작하는 번호입니다. 여러 원문이 같은 근거를 만족하면 압축으로 빠진 경우를 먼저 표시하고, 이외에는 가장 높은 순위의 일치 후보를 기준으로 합니다. 한 문항에 여러 진단이 붙을 수 있습니다.
