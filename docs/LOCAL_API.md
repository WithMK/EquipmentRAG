# EquipmentRAG Local API

[Agent 근거 검색과 MCP 연동](AGENT_MCP.md)에서 문서·코드 선별, 원문 재조회, Windows 실행 예제를 확인할 수 있습니다.
외부 Agent는 [답변 검증](AGENT_MCP.md#외부-agent의-답변-검증)에 따라 `POST /v1/verify-evidence`로 검색 ID와 초안을 보낼 수 있습니다.

Phase 18 API는 Context Orchestrator나 사내 도구가 EquipmentRAG 검색과 답변 기능을
JSON으로 호출할 수 있게 합니다. 외부 Web Framework를 추가하지 않으며 Python 표준
라이브러리만 사용합니다.

## 시작

기본값은 현재 PC에서만 접근 가능한 Loopback 주소입니다.

```powershell
python -m app serve `
  --config config\config.local.yaml `
  --host 127.0.0.1 `
  --port 8765
```

같은 주소의 `/` 경로에서는 폐쇄망 Local UI가 제공됩니다. UI 사용법은
`docs/LOCAL_UI.md`를 참고합니다.

원격 주소에 바인딩하려면 `--allow-remote`와 [R2 읽기 권한](READ_ACCESS.md)을 모두 설정합니다.
보호 모드에서는 Bearer 헤더가 필요합니다. 아래 단일 자료형 예시는 해당 권한을 가진 키로 실행하세요.
보호 모드에서 대화 이력과 별도 검색문은 거부됩니다. 내장 HTTP에는 TLS가 없습니다.
응답의 finish_reason은 [보류 계약](READ_ACCESS.md#보류-계약)에 따라 처리하세요.

## 준비 상태와 요청 취소

[운영 API](OPERATIONS_R4.md#2-상태-진단과-취소)에서 `POST /v1/ready`, `X-Request-ID`, `POST /v1/cancel`과 409·429·503 처리 방법을 확인합니다.

## Health Check

Health Check는 Embedding 모델이나 LLM을 로드하지 않습니다.

```powershell
Invoke-RestMethod http://127.0.0.1:8765/health
```

## 근거 검색

`POST /v1/retrieve`는 LLM을 호출하지 않고 검색 근거만 반환합니다.

```powershell
$body = @{
  query = "Loader Vacuum 알람 조건"
  source_type = "all"
  top_k = 6
  include_content = $false
  filters = @{
    code = @{
      class_name = "LoaderController"
    }
    document = @{
      unit = "Loader"
      document_type = "Maintenance Manual"
    }
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8765/v1/retrieve `
  -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

`source_type`은 `code`, `document`, `all` 중 하나입니다. 문서 Revision이 지정되지
않으면 기본적으로 `document_status=active`, `is_latest=true`가 적용됩니다.

지원 Filter:

- Code: `equipment`, `repository`, `relative_path`, `class_name`, `method_name`
- Document: `project`, `equipment`, `unit`, `document_type`, `revision`,
  `document_status`, `is_latest`, `document_id`, `file_extension`

원문 코드나 문서 본문은 기본 응답에서 제외됩니다. 신뢰할 수 있는 호출자가 실제
Context를 필요로 할 때만 `include_content=true`로 지정합니다.

## 근거 기반 답변

`POST /v1/answer`는 검색 후 설정된 로컬 llama.cpp 또는 Ollama를 호출합니다.

```json
{
  "question": "Loader Vacuum 알람 원인과 복구 절차는?",
  "retrieval_query": "Loader Vacuum 알람 원인 복구 절차",
  "source_type": "all",
  "top_k": 6,
  "temperature": 0.1,
  "max_tokens": 800,
  "include_content": false,
  "conversation": [
    {
      "role": "user",
      "content": "Loader Vacuum 알람 원인은?"
    },
    {
      "role": "assistant",
      "content": "Vacuum Sensor 상태가 주요 근거입니다."
    }
  ],
  "filters": {
    "document": {
      "unit": "Loader"
    }
  }
}
```

- `question`: 이번 Turn에서 사용자가 실제로 한 질문입니다.
- `retrieval_query`: ContextManager가 대명사와 생략어를 해소한 검색용 질의입니다.
  생략하면 `question`을 그대로 검색합니다.
- `conversation`: 이전 대화의 `user`/`assistant` Message 배열입니다. `user`부터
  교대로 배치하고 마지막은 `assistant`여야 하며 최대 20개 Message를 허용합니다.

EquipmentRAG는 이 대화를 현재 요청의 이해에만 사용하며 Session을 저장하지 않습니다.
Session ID, 장기 Memory, 만료와 삭제는 호출 측 ContextManager가 관리합니다.

응답에는 `answer`, `model`, `finish_reason`, `usage`와 답변 생성에 제공된 `sources`가
포함됩니다. 검색 결과가 없으면 LLM을 호출하지 않고 `finish_reason=no_context`를
반환합니다.

## 안전 제한

- 요청 Body 최대 크기: 1 MiB
- JSON Object와 UTF-8만 허용
- 알 수 없는 Field 거부
- Model Service는 Source Type별로 Lazy Initialization 후 재사용
- 동시 Model 추론은 Process 안에서 직렬화
- 응답은 `Cache-Control: no-store`와 `X-Content-Type-Options: nosniff` 적용
- API를 통한 색인, 파일 수정, Command 실행 기능은 제공하지 않음

설비 Source와 문서 내용이 응답에 포함될 수 있으므로 API Log, Reverse Proxy Log와
호출 애플리케이션의 저장 정책도 사내 보안 기준에 맞춰야 합니다.
