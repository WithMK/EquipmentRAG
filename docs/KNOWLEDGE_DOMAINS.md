# Phase 6 · Work, Equipment, Reference, Code

자료를 작성한 목적에 따라 문서 폴더를 한 번 선택합니다. 설비의 현행본이 바뀌어도 파일을 옮기지 않습니다. 코드는 기존 C# 색인 경로에서 검색합니다.

| 영역 | 저장 예시 | 확인할 내용 |
| --- | --- | --- |
| Work | `01_Work/2026/협의/히팅삭제.md` | 메일·보고·회의에서 누가 언제 무엇을 제안하거나 결정했는지 |
| Equipment | `02_Equipment/PreAlign/Sequence_v2.9.md` | 해당 설비의 시퀀스, I/O, 동작 조건, 검사·로그 규격 |
| Reference | `03_Reference/제조사/모터.pdf` | 전체 형번과 옵션이 일치하는 부품의 사양과 적용 조건 |
| Code | 설정된 Git 작업 폴더의 `Loader.cs` | 색인한 저장소의 클래스, 메서드, 분기와 복구 처리 |

메일 본문과 첨부 매뉴얼은 각각 Work와 Reference에 보관합니다. 메일에는 원문 링크와 첨부 자료의 경로를 남깁니다. 결정 배경과 개정된 시퀀스를 연결하려면 협의 문서에 문서 ID와 개정 번호를 적습니다. 생산 로그, 엔코더 원본과 검사 이미지는 DatasetHub에서 관리합니다.

## 등록 방법

- 일반 색인기는 `document.source_paths`에 등록한 루트 자체 또는 그 바로 아래의 폴더명으로 분류합니다. 영문 대소문자를 구분하지 않습니다. 더 아래의 폴더명은 자유롭게 정합니다. 기존 위치의 문서는 미분류로 계속 검색됩니다.
- [Windows 실행기](WINDOWS_LAUNCHER.md)는 `documents` 바로 아래 기존 파일과 위 세 폴더의 하위 파일을 감시합니다. 서로 다른 경로의 동명 파일은 별도로 등록합니다. 문서 또는 메타데이터 파일만 바뀌어도 갱신합니다.
- 일반 색인은 기존 명령으로 다시 수행합니다. 발행 세대를 운영한다면 [세대 발행과 검증](INDEX_INTEGRITY.md)을 거쳐 승인된 세대로 전환합니다. 기존 색인에 새 분류가 소급해서 붙지는 않습니다. 기존 컬렉션과 SQLite 테이블을 그대로 사용합니다.
- 코드는 기존 소스 경로에 준비한 버전을 색인합니다. 이 기능은 Git 원격 저장소를 동기화하거나 설비 PC의 바이너리를 조사하지 않습니다.

### 파일 옆에 기록할 정보

`Sequence_v2.9.md`와 같은 폴더에 `Sequence_v2.9.md.metadata.yaml`을 UTF-8로 저장합니다. 아래 값은 예시입니다. 설비와 프로젝트는 실제 설정과 맞춥니다.

```yaml
equipment: TRIM-01
project: MLCC
unit: PreAlign
document_id: TRIM-SEQ
revision: v2.9
document_type: sequence
document_status: active
is_latest: true
```

| 파일 | document_id | revision | document_status | is_latest |
| --- | --- | --- | --- | --- |
| Sequence_v2.8.md | TRIM-SEQ | v2.8 | obsolete | false |
| Sequence_v2.9.md | TRIM-SEQ | v2.9 | active | true |
| Sequence_v3.0.md | TRIM-SEQ | v3.0 | review | false |

v3.0을 적용할 때 v2.9를 `obsolete / false`, v3.0을 `active / true`로 바꾸고 다시 색인합니다. 같은 설비·프로젝트·문서 ID에 여러 판이 있으면 개정 번호가 각각 달라야 하며 현행본은 하나여야 합니다. 일반 색인과 Windows 폴더 감시에서는 충돌한 경로를 보고하고 갱신을 중단합니다. 파일 수정일이나 가장 높은 번호로 자동 승격하지 않습니다.

- Equipment와 Reference는 파일명 끝의 `_v2.9`, `_R2`, `_rev3_20261222` 등의 표기를 읽습니다. 명시한 값이 없으면 개정 표기를 뺀 상대 경로로 문서 ID를 만듭니다. 폴더·이름·확장자가 달라져도 같은 계열로 유지하려면 문서 ID를 직접 지정합니다.
- 개정 번호가 있는 Equipment의 기본 상태는 `review`입니다. 개정 정보가 없는 단독 문서는 기존 로컬 기본값을 유지합니다. [보호 모드](READ_ACCESS.md)에서는 모든 영역의 문서에 프로젝트와 개정 정보가 필요합니다.
- Work의 `created_date`는 실제 발신일·회의일·보고일로 기록합니다. 서로 다른 메일은 각각 고유한 문서로 등록합니다. 예를 들어 `document_type: mail`, `author: 설비담당`, `created_date: 2026-12-01`을 사용합니다. 관련성이 같은 후보에서는 이 날짜를 우선하며, 과거 기록도 검색합니다.
- 부품은 설비의 장착 목록과 제조사 자료 양쪽에 `manufacturer`, `model_number`를 기록합니다. 옵션 접미사까지 동일한 값을 사용합니다. 여러 형번이 섞인 표에는 파일 전체를 대표하는 단일 형번을 임의로 지정하지 않습니다.
- UTF-8 MD·TXT의 앞 8 KiB에서는 `유닛:`, `제조사:`, `형번:`, `작성자:`, `발신자:`, `발신일:`, `회의일:`, `보고일:`로 시작하는 줄을 읽습니다. 날짜는 YYYY-MM-DD로 작성합니다. 값이 여러 개면 추정하지 않습니다. 별도 YAML에 지정한 값이 우선합니다. 폴더 분류와 읽기 권한은 본문에서 바꿀 수 없습니다.

## 질문별 검색 기준

검색은 요청이 허용한 자료 범위 안에서 수행합니다. 식별자 일치와 본문 관련성을 확인한 뒤 질문에 필요한 영역별 후보를 우선합니다. 일치하는 근거가 없거나 출력 예산이 작으면 모든 영역이 반환되지는 않습니다.

| 질문 | 먼저 확인하는 근거 | 확인할 때 주의할 점 |
| --- | --- | --- |
| PreAlign에서 Table로 몇 개씩 이송하나? | Equipment | 동시 공급량과 Table 이송량을 구분 |
| PreHeating을 왜 삭제했나? | Work → Equipment | 협의 사유와 현행 시퀀스 구분 |
| 장착된 모터의 정격 토크는? | Equipment → Reference | 현행 장착 형번과 동일한 매뉴얼 대조 |
| 진공 감지 실패 시 실제 SW 처리는? | Code → Equipment | 배포 빌드와 커밋, 처리 분기 확인 |
| 협력업체와 합의한 내용이 구현에 반영됐나? | Work → Equipment → Code | 합의, 사양 변경, 구현을 각각 인용 |
| 전 개정 대비 변경 사항은? | Equipment → Work | 이전 판은 아래 이력 조회로 별도 확인 |

### Phase 7.3 · 축 번호로 장착 부품 찾기

`AX12 모터 형번 알려줘`는 개정이 확인된 현행 Equipment에서 해당 축에 연결된 형번을 찾습니다. `AX12`, `ax12`, `AX-12`, `AX_12`는 같은 축으로 봅니다. `AX120`, `AX012`, `AX12-P`, `AX4R-022N-NNNN-FL`은 다른 식별자입니다. 이 규칙은 부품 식별·사양 질문에 적용하며, 메일 협의나 코드 구현을 묻는 질문은 기존 검색 정책을 따릅니다.

한 축의 장착 자료에 다음과 같이 메타데이터를 붙이면 됩니다. 아래 형번과 제조사는 검증용 가상 값입니다.

```yaml
unit: AX12
document_id: demo-ax12-motor
revision: v2.9
document_status: active
is_latest: true
model_number: TK-A12
manufacturer: 모의
```

- 축 표기는 `unit`, 절 제목 또는 본문에 적습니다. 형번은 `model_number` 또는 지원하는 문서의 `형번:` 줄에서 가져옵니다. 여러 축이 한 표에 섞여 있으면 축별로 구분된 근거를 준비합니다. 표의 각 행과 형번을 자동으로 연결하지 않습니다.
- `AX12 모터 정격 토크`에는 같은 설비와 프로젝트의 Reference도 필요합니다. 형번은 옵션 접미사까지, 제조사는 장착 자료에 기록된 경우 일치해야 합니다. 하이브리드·FTS 검색에서는 확인한 형번으로 매뉴얼을 한 번 더 찾습니다. 처음 지정한 검색 필터와 권한은 유지됩니다.
- 검색된 현행 후보에 축이 여러 개이거나 형번이 서로 다르면 `INSTALLED_MODEL_UNCONFIRMED`로 표시하고 추측하지 않습니다. 매뉴얼이 누락되거나 근거 예산이 부족하면 `MATCHING_REFERENCE_MISSING` 경고를 확인합니다. 과거 자료는 아래 이력 조회로만 비교합니다.
- 기존 DB 형식은 유지합니다. 축 번호가 `unit` 메타데이터에만 있거나 밑줄로 표기된 기존 자료는 새 검색어를 반영하려면 해당 자료를 다시 색인합니다.

### 입력, 출력과 알람

`DI-12`, `DI_12`, `di12`는 같은 입력입니다. `DO12`, `DI012`, `DI120`은 각각 다른 주소입니다. 숫자만 있는 `DI`, `DO`, `IO` 주소와 `E-731`, `ALM_204` 같은 알람 표기를 처리합니다. 원문은 그대로 반환합니다. 여러 신호를 묻는 질문에서는 근거 수와 토큰 한도로 하나라도 빠지면 답변을 보류합니다. 상태와 수치는 한 행의 태그와 대응해야 합니다. 한 행에 여러 신호가 섞인 경우 한 줄씩 구분한 자료를 권장합니다.

기존 Windows 관리형 색인에서 식별자 표기와 메타데이터 검색을 갱신하려면 [재색인 절차](WINDOWS_LAUNCHER.md)를 참고하세요.

### 검색 요청

기존 `source_type`은 `all`, `document`, `code`를 유지합니다. 문서만 검색할 때 `filters.document.domain`은 `work`, `equipment`, `reference` 중 하나입니다. 아래 예를 `POST /v1/context` 또는 MCP `search_knowledge`에 사용합니다.

```json
{
  "query": "TK-A12 정격 토크",
  "source_type": "document",
  "filters": {
    "document": {"domain": "reference", "manufacturer": "Demo", "model_number": "TK-A12"}
  }
}
```

`/v1/retrieve`와 `/v1/context`는 `policy.preferred_domains`와 `policy.warnings`를 제공합니다. 실제 출처는 `sources`의 `domain`, `document_id`, `revision`, `document_status`, `is_latest` 또는 코드의 상대 경로·메서드로 확인합니다. 문서 필터를 사용해도 `source_type: all`에는 코드가 포함될 수 있습니다.

### 이전 개정과 검토본

읽기 권한을 별도로 설정하지 않은 로컬 환경에서 `POST /v1/context` 또는 MCP `search_knowledge`에 다음과 같이 한 판씩 지정합니다.

```json
{
  "query": "PreAlign 이송",
  "source_type": "document",
  "history": true,
  "filters": {"document": {"domain": "equipment", "document_id": "TRIM-SEQ", "revision": "v2.8"}}
}
```

이력 조회에 성공하면 `HISTORICAL_REFERENCE`를 반환합니다. 현행본은 `history`와 `revision`을 빼고 별도 조회합니다. 두 결과를 비교할 때 각 개정과 상태를 함께 표시합니다. 이력 조회의 검색 ID로 현행 답변을 검증하면 `HOLD`가 됩니다. 보호 모드에서 이력 조회는 403으로 거부하며, 기존 읽기 범위를 넓히지 않습니다.

### 현장 적용 근거

[읽기 권한](READ_ACCESS.md)의 코드 저장소 항목에 담당자가 승인한 `software_build`, `generation` 및 선택 항목 `source_commit`을 함께 기록합니다. `source_commit`은 배포 기록과 대조한 40자리 Git 커밋 SHA입니다. 검색 요청으로 승인 정보를 지정할 수 없습니다.

| 경고 | 확인할 항목 |
| --- | --- |
| DEPLOYMENT_UNCONFIRMED | 배포 빌드, 대응 커밋 또는 코드 근거 누락 |
| COMMIT_UNCONFIRMED | 요청한 전체 SHA와 승인된 커밋이 다르거나 코드 근거 누락 |
| INSTALLED_MODEL_UNCONFIRMED | 개정이 확인된 현행 설비 자료의 장착 형번이나 제조사가 모호함 |
| MATCHING_REFERENCE_MISSING | 장착 형번과 일치하는 매뉴얼 누락 또는 제조사 불일치 |

경고가 있으면 검색 근거를 참고 자료로만 사용합니다. 답변 생성과 외부 초안 검증은 해당 주장의 근거가 부족하면 보류합니다. `verify_evidence`는 실제로 인용한 근거만 검사합니다.

## 검증

저장소 루트에서 `python -m unittest discover -s tests -v`를 실행합니다. MCP 왕복 시험에는 [MCP 의존성](AGENT_MCP.md)이 필요합니다. `test_knowledge.py`는 분류·개정 전환·형번·배포 조건을, `test_launcher.py`는 동명 파일과 YAML 갱신을 검증합니다. `test_domain_integration.py`는 임시 설비 자료와 고정 임베딩을 사용해 실제 ChromaDB, SQLite FTS5, API, MCP를 연결하고 질문 유형별 출처 순서와 권한을 확인합니다. `test_axis_lookup.py`는 유사 축 번호·옵션·현행 개정과 장착 형번의 충돌을 검사합니다. 운영 모델의 검색 품질과 실물 설비의 배포 상태는 이 시험 범위에 포함되지 않습니다.
