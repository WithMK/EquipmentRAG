# Agent 근거 검색과 MCP 연동

기존 EquipmentRAG 서버가 검색, 순위 결정, 권한 검사, 근거 선별과 원문 보관을 담당한다.
MCP 클라이언트는 별도 stdio 프로세스에 연결한다. 이 프로세스는 읽기 도구 네 개를 노출하며
모델이나 색인을 열지 않는다. 이 기능을 위해 기존 색인을 다시 만들 필요는 없다.
기존 `/v1/retrieve`, `/v1/answer`, 웹 UI와 설정은 그대로 사용할 수 있다.

[Work · Equipment · Reference · Code 검색 기준](KNOWLEDGE_DOMAINS.md)에서 폴더 구성, 현행본 전환, 형번·배포 확인과 이력 조회 방법을 설명합니다.

## 시작하기

1. 이 브랜치의 소스로 [기존 서버](LOCAL_API.md) 또는 [Windows 공통 실행기](WINDOWS_LAUNCHER.md)를 시작한다.
   기본 포트는 각각 8765, 18765다. 아래 예제는 개인 PC 문서 검색용 공통 실행기를 가정한다.
2. MCP를 사용할 PC에서 Python 3.12 가상환경을 준비한다. 기존 API 서버 환경에는 MCP 패키지가 필요 없다.
3. 클라이언트에 아래 실행 파일과 인수를 등록하고 도구 목록을 확인한다.

저장소 루트에서 실행한다. 인터넷 사용이 가능한 개발 PC에서는 다음 명령으로 설치할 수 있다.

```powershell
py -3.12 -m venv .venv-mcp
.\.venv-mcp\Scripts\python.exe -m pip install -r requirements-mcp.txt
```

폐쇄망으로 반입할 때는 동일한 Windows 아키텍처와 Python 버전의 준비 PC에서 첫 줄을 실행한다.
승인된 절차로 wheel 파일과 의존성 목록을 옮긴 뒤 대상 PC의 가상환경에 설치한다.

```powershell
py -3.12 -m pip download --only-binary=:all: -r requirements-mcp.txt -d wheelhouse-mcp
.\.venv-mcp\Scripts\python.exe -m pip install --no-index --find-links wheelhouse-mcp -r requirements-mcp.txt
.\.venv-mcp\Scripts\python.exe -m pip check
```

아래는 stdio 클라이언트용 설정 예시다. 경로와 포트는 환경에 맞게 바꾼다.
서버가 표준 입력에서 요청을 기다리는 동안 별도의 UI가 표시되지 않는다.

```json
{
  "mcpServers": {
    "equipment-rag": {
      "command": "D:\\RagRuntime\\EquipmentRAG\\.venv-mcp\\Scripts\\python.exe",
      "args": [
        "D:\\RagRuntime\\EquipmentRAG\\app\\mcp_server.py",
        "--url", "http://127.0.0.1:18765", "--local"
      ]
    }
  }
}
```

- `--local`은 읽기 인증을 쓰지 않는 개인용 루프백 IP에 한해 사용한다. 같은 PC에서 접근하는 사용자끼리는 격리되지 않는다.
- [읽기 권한](READ_ACCESS.md)을 설정한 서버에서는 `--local`을 빼고 MCP 프로세스의 환경 변수
  `EQUIPMENT_RAG_API_KEY`에 전용 읽기 키를 제공한다. 클라이언트가 환경 변수를 전달하는지 확인한다.
  키는 인수, 검색문, 저장소에 기록하지 않는다. 서버 측 권한도 검색 전용이면 `allow_answer`를 끈다.
- 기본 주소는 `http://127.0.0.1:8765`다. 원격 접속에는 유효한 인증서와 HTTPS 종단이 필요하다.
  내장 서버는 HTTP를 제공한다. 어댑터는 HTTP 프록시 환경 변수와 리다이렉트를 사용하지 않는다.
  인증이나 서비스 오류가 발생해도 다른 주소나 로컬 모드로 자동 전환하지 않는다.

## 도구와 API

| 사용 순서 | MCP 도구 | 기존 서버의 HTTP 경로 | 반환 정보 |
| --- | --- | --- | --- |
| 1 | `get_scope()` | 보호 모드 `POST /v1/scope`, 로컬 `GET /health` | 승인된 범위 또는 로컬 설비명 |
| 2 | `search_knowledge(...)` | `POST /v1/context` | 상태, 발췌문 또는 코드, 출처, 근거 ID와 통계 |
| 3 | `get_evidence(evidence_id)` | `POST /v1/evidence` | 선택된 근거 한 건의 압축 전 색인 본문과 출처 |
| 4 | `verify_evidence(retrieval_id, answer)` | `POST /v1/verify-evidence` | 외부 Agent 초안의 규칙 검사 결과와 줄별 사유 |

문서 전용 권한과 공통 실행기에서는 `source_type`을 `document`로 지정한다. 코드만 읽을 때는
`code`, 두 가지를 모두 허용할 때는 `all`을 사용한다. 문서와 코드의 필터 형태는 [검색 API](LOCAL_API.md)와 같다.
다음 예는 합성 자료에 포함된 알람을 조회한다. MCP 인수와 POST 본문에 같은 JSON을 쓴다.

```json
{
  "query": "E-024 정렬 응답 지연 기준",
  "source_type": "document",
  "top_k": 20,
  "max_sources": 8,
  "max_chars": 12000,
  "max_tokens": 4000,
  "compression": true
}
```

`status`가 `SUCCESS`이면 `sources`에서 필요한 항목의 `evidence_id`를 그대로 재조회에 사용한다.
`source_id`는 해당 검색에서의 인용 표기이고 `record_id`는 색인 레코드다. 문서의 `text`와 코드의
`code`는 인용할 자료로만 취급한다. 문서명·개정·섹션, 코드 상대 경로·메서드·행 범위 등 존재하는 출처 정보가 함께 반환된다.

```json
{"evidence_id":"<sources에서 받은 evidence_id>"}
```

재조회 결과의 `source`는 저장한 한 개의 색인 청크다. 원본 파일 전체나 임의 경로는 열 수 없다.
검색 질문과 선택한 원문은 서버 프로세스 메모리에 최대 10분 동안 보관한다. 최대 128회 검색, 질문과 원문 UTF-8 기준 합계
32 MiB 내에서 오래된 검색부터 제거한다. 프로세스 재시작, 관리형 색인 갱신, 퇴출, 만료 또는 다른
읽기 권한으로 조회하면 404가 반환된다. 발행 세대가 바뀌면 기존 서버가 503으로 차단한다.
새 세대에 맞는 서버와 권한을 확인하고 다시 검색한다. 여러 서버를 운영하면 같은 프로세스로 재조회해야 한다.

## 외부 Agent의 답변 검증

검색에 성공한 뒤 같은 서버와 같은 읽기 키로 초안을 검사한다. `allow_answer: false`인 검색 전용 키도
사용할 수 있다. 검증은 서버가 보관한 검색 질문과 압축 전 원문을 읽으며 LLM 호출이나 재검색을 하지 않는다.
검증 요청에는 질문이나 근거 본문을 따로 넣지 않는다.

예를 들어 합성 자료에서 `source_type: "document"`로 검색해 `S1`에서 ‘E-024 … 모의 기준은 500ms이다’를 찾았다면
다음과 같이 요청한다. ID는 해당 응답의 실제 값으로 바꾼다.

```json
{
  "retrieval_id": "<검색 결과의 retrieval_id>",
  "answer": "E-024 기준은 500ms [S1]"
}
```

한 줄에는 한 가지 사실만 적고 줄 끝에 해당 근거를 붙인다. `[S1]`, `[D1]`, `[C1]` 또는 대괄호로 감싼
전체 `evidence_id`를 쓸 수 있다. 여러 근거를 한 줄에 인용하면 각각이 그 줄을 뒷받침해야 한다.
근거 번호는 자료형과 검색마다 달라진다. 다른 검색의 전체 ID를 섞을 수 없다.
최대 16,000자, 64줄, 인용 128개까지 허용한다. 인용한 청크의 원문 합이 512,000자를 넘으면 검색 범위를 좁힌다.

| 초안 예시 | status | issues의 주요 사유 |
| --- | --- | --- |
| E-024 기준은 500ms [S1] | PASS | 빈 배열 |
| E-024 기준은 800ms [S1] | REJECT | VALUE_MISMATCH |
| E-024 기준은 500초 [S1] | REJECT | UNIT_MISMATCH |
| E-024 기준은 500ms 이하 [S1] | REJECT | CONDITION_MISMATCH. 이 예제의 원문에는 상한 조건이 없다. |
| E-024 자동 재기동 [S1] | HOLD | UNSUPPORTED_CLAIM |

응답은 `status`, `method`(rules), `retrieval_id`, `scope`, `evidence_ids`, `issues`를 포함한다.
각 오류는 `code`와 해당되는 경우 1부터 시작하는 `line`, `source_id`를 제공한다.
검사 결과에 입력 초안이나 원문을 다시 보내지 않는다.

- **PASS**일 때만 검사한 초안을 그대로 표시하는 방식으로 클라이언트를 구성한다. 문장을 수정하면 다시 검사한다.
- **REJECT**이면 누락·무효 인용, 값·단위·경계, 알람, I/O·축·함수 식별자, 문서 개정 표기를 확인하고 해당 줄을 고친다.
- **HOLD**이면 원문을 확인한다. 한 줄의 복수 주장은 나누고, 질문의 알람이나 메서드 근거가 빠졌으면 다시 검색한다.
  의미나 조건을 확인할 수 없으면 답변을 보류한다.
- 오류 또는 응답 누락 시 초안을 통과 처리하지 않는다. 404는 같은 권한으로 다시 검색하고 503은 발행 상태부터 확인한다.

검증 도구를 등록해도 외부 Agent의 출력을 자동 차단하지 않는다. Agent 앱에서 초안을 표시하기 직전에
호출하고 결과에 따라 표시를 제어해야 한다. 규칙은 인용, 식별자, 표기된 수치와 일부 비교 표현, 원문 어휘를 대조한다.
단위 환산, 계산, 동의어, 생략된 조건, 부정 표현, 복잡한 표의 대응 관계와 문장의 의미 전체는 보장하지 않는다.
정확한 의역도 보류될 수 있다. 설비 동작 승인에는 원문과 담당자 검토가 필요하다.

## 선별과 보류 기준

- 기존 검색과 설정된 재순위화 이후에 처리한다. `top_k`는 후보 수로 MCP 기본 20, REST 생략 시 기존 설정을 따른다.
  `max_sources`는 최대 반환 개수다. 두 수의 허용 범위는 1~100이다. 질의는 최대 4096자다.
- 알람 번호는 경계를 확인하고 복수 알람을 우선 포함한다. 함수명 등 식별자와 코드·문서 양쪽의 근거를 고려한다.
  동일 출처에서 원문까지 일치하는 중복을 제거한다. 순위가 바뀌어도 기존 인용 번호를 유지하므로 번호가 건너뛸 수 있다.
- MD, TXT, DOCX의 빈 줄로 구분된 문단을 발췌한다. 제목, 질의와 일치한 문단, 수치·주의·예외 등 규칙에 걸리는 문단을 유지한다.
  코드, 코드 블록이 포함된 청크, 페이지·슬라이드·시트 자료는 원문 단위로 선택한다. 생략이 있으면 `compressed`가 참이다.
  중요 조건을 판단할 때는 원문을 재조회한다. `compression: false`로 발췌만 끌 수 있다.
- 기본 한도는 근거 8건, 12,000자, 추정 4,000토큰이다. 문자와 추정 토큰의 최대 설정값은 각각 200,000과 65,536이다.
  근거 ID와 출처를 포함한 `sources` 배열의 공백 없는 JSON을 기준으로 ASCII 3자당 1토큰(올림),
  나머지 문자당 2토큰을 계산한다. 실제 모델 토큰 수와 MCP 응답 전체 크기는 다를 수 있다.
  한도를 넘는 항목은 중간에서 자르지 않고 건너뛴다.
- [관리형 llama.cpp 설정](PHASE71_RESOURCES.md)에서만 선택 인자 `used_tokens`를 지원한다.
  이번 근거 배열을 제외한 전체 입력 토큰 수를 전달하면 서버가 출력과 여유 공간을 먼저 확보하고
  모델 토크나이저로 근거를 선별한다. 보호 모드에서는 답변 권한이 필요하다.
  `stats.model_tokens`가 실제 근거 배열의 토큰 수이며 `estimated_tokens`는 기존 추정치다.
- `stats`의 `candidate_count`, `candidate_chars`는 선별기에 도달한 후보 기준이다.
  `selected_original_chars`와 `returned_chars`를 비교하면 선택된 본문의 압축 효과를 볼 수 있다.
  `context_chars`와 `estimated_tokens`는 출처까지 포함한다.

| 검색 상태 | 처리 기준 |
| --- | --- |
| `SUCCESS` | 근거와 출처를 확인한 뒤 초안을 작성하고 `verify_evidence`를 호출한다. |
| `NO_EVIDENCE` | 후보가 없다. 자료 등록 상태와 검색 범위를 점검한다. |
| `INSUFFICIENT_EVIDENCE` | 식별자·알람 근거 또는 예산이 부족하다. 검색 조건을 점검한다. |
| `REVISION_CONFLICT` | 현행 개정 또는 적용 범위를 특정할 수 없다. |
| `VALUE_CONFLICT` | 같은 항목의 기준값이 충돌한다. 서로 다른 Unit이 명시된 경우에만 분리한다. |

보류 시 `sources`는 빈 배열이고 `retrieval_id`는 null이다. MCP 오류에는 `ACCESS_DENIED`, `NOT_FOUND`,
`BUSY`, `SERVICE_UNAVAILABLE` 등이 있다. 오류 응답에 HTTP 서버의 내부 오류 본문은 전달하지 않는다.

## 회귀 검증

개발 PC에서 기본 의존성과 `requirements-mcp.txt`를 모두 설치한 환경으로 실행한다.
MCP가 없으면 선택 의존성 시험은 건너뛴다. 별도 가상환경의 서버를 검증하려면
`EQUIPMENT_MCP_PYTHON`에 해당 Python 실행 경로를 지정한다.

```powershell
python -m examples.r0.fts_baseline --equipment-terms
python -m unittest discover -s tests -v
python -m compileall -q app deploy tests
python -m pip check
```

합성 자료에서 기존 R3 FTS는 상위 5건 기준 26문항 중 25문항, 기대 근거 34건 중 33건을 찾았다.
같은 후보에 선별을 적용하면 명시적으로 요청한 구판 2건은 보류하며 현행 24문항 중 23문항,
기대 근거 32건 중 31건을 찾았다. 혼합 질문 8건은 모두 코드와 문서를 함께 유지했다.
`lab-11`의 ‘제품이 떨어지지 않는 경우’는 ‘흡착 해제 지연’과 어휘가 겹치지 않아 FTS에서 누락된다.
이 결과는 합성 자료의 어휘 검색 지표다. 통합 시험은 시험 벡터로 ChromaDB, FTS, 실제 HTTP와 stdio를 연결한다.
현장 BGE-M3 검색과 실제 클라이언트의 결과는 운영 환경에서 별도로 측정한다.
