# Phase R2 · 설비별 읽기 권한과 답변 보류

## 적용 순서

1. 서비스 계정과 관리자만 원본, 세대 디렉터리, FTS, 로그와 백업을 읽도록 OS 권한을 제한한다. CLI와 Python 내부 호출은 이 권한을 가진 관리자가 사용한다. HTTP 키는 디스크 접근을 통제하지 않는다.
2. [R1 전환 절차](INDEX_INTEGRITY.md)에 따라 승인 대상 코드와 문서로 새 세대를 만들고 검증한다. 설비·프로젝트마다 문서 계열의 document_id, revision, active 및 is_latest를 확인한다. 코드 repository 값은 색인된 저장소 이름을 사용한다.
3. 담당자가 배포 기록과 대조해 한 세대가 해당 SW 빌드에 적용되는지 승인한다. 같은 자료 범위에 여러 빌드의 원본을 섞지 않는다. 서버가 바이너리나 개별 청크에서 빌드를 추론하지 않는다. 잘못된 매핑은 관리자가 교정해야 한다.
4. 서비스를 중지하고 세대를 선택한 뒤 같은 설정 파일에 아래 항목을 추가한다. 예시 ID는 실제 발행 ID로 바꾼다. 포털 전용과 Hermes 전용 키를 분리한다.

```yaml
generation_root: D:/RagSite/generations
read_access:
  - token_env: EQUIPMENT_RAG_PORTAL_KEY
    equipment: lab
    project: lab
    software_build: DEMO-3.1
    generation: "0123456789abcdef0123456789abcdef"
    allow_answer: true
  - token_env: EQUIPMENT_RAG_API_KEY
    equipment: lab
    project: lab
    repository: code
    software_build: DEMO-3.1
    generation: "0123456789abcdef0123456789abcdef"
```

5. 서비스 시작 환경에 각각 독립적으로 생성한 임의 키를 주입한다. 공백 없는 인쇄 가능 ASCII 24자 이상이어야 한다. 설정 파일에는 환경변수 이름만 기록한다. 키 누락·중복, 비어 있는 승인 목록, 발행 ID 불일치는 기동을 차단한다. 발행본에서 관리 업로드는 사용할 수 없다.
6. API와 연동 서비스를 재시작한다. 키나 승인 범위를 변경하거나 롤백할 때도 같은 절차로 검증한다. 서버는 기동 시의 세대와 키를 유지한다. 구세대 접근을 철회할 때 기존 프로세스를 모두 종료한다.

`read_access`를 생략하면 기존 개인용 루프백 동작이 유지된다. 공용 PC에서는 인증 없이 실행하지 않는다. 원격 바인딩은 읽기 권한 설정과 `--allow-remote`가 모두 필요하다. 내장 HTTP 서버는 TLS를 제공하지 않는다. 키와 문서가 평문으로 네트워크를 건너지 않도록 루프백과 인증된 TLS 프록시를 사용한다. 프록시의 헤더·본문 기록과 캐시를 끈다.

## 연동 계약

- 요청마다 `Authorization: Bearer <키>`를 보낸다. 공개 GET /health의 read_auth로 활성화 여부만 확인한다. 읽기 키가 없거나 틀리면 401, 승인 밖의 자료형·필터·기능은 403이다.
- POST /v1/scope에 빈 JSON 객체를 보내면 해당 키의 scope를 받는다. equipment, project, repository, software_build, generation을 서버 등록값과 대조한다. 검색과 답변에도 같은 scope가 포함된다.
- POST /v1/retrieve와 /v1/answer는 project가 있으면 document, repository가 있으면 code, 둘 다 있으면 all을 허용한다. 기본값 all에 주의한다. 서버는 설비와 소유 범위를 고정한다. 문서는 active, 최신, 식별자·개정이 있는 자료만 반환한다. 구판 revision을 요청해도 이 조건은 유지된다.
- allow_answer는 기본 false다. 보호 모드에서는 conversation과 retrieval_query를 받지 않는다. 웹은 키를 메모리 내 입력란에만 보관한다. 다른 사용자는 브라우저 세션을 분리한다.
- Hermes는 검색 전용 키로 /v1/retrieve를 호출한다. 이 경로의 자체 생성 답변은 Hermes와 호출자가 따로 검증한다. 동일한 설비/빌드가 사용되도록 포털과 Hermes의 RAG 주소 및 검색 키를 일치시킨다. 서로 다른 사용자 집단은 인스턴스와 기록 저장소도 분리한다.
- /v1/context로 얻은 검색 ID는 동일한 읽기 권한과 색인에서 /v1/verify-evidence에 사용할 수 있다. [외부 Agent 답변 검증](AGENT_MCP.md#외부-agent의-답변-검증)은 초안을 생성하지 않으므로 검색 전용 키로 호출할 수 있다.

## 보류 계약

답변 소비자는 finish_reason이 stop 또는 eos이고 인용이 유효한 경우만 생성 본문으로 표시한다. 보류 시에는 생성 초안을 반환하지 않는다. 안전한 원문이 남아 있으면 sources에서 확인한다.

| finish_reason | 확인 사항 |
|---|---|
| no_context, insufficient_evidence | 검색 결과 없음, 알람 번호 불일치, 보호 모드에서 일치 용어 없음 등 |
| revision_conflict, conflicting_values | 적용 개정 또는 같은 이름으로 표시된 기준값의 충돌 |
| invalid_citation, missing_citation | 현재 근거 번호와 형식, 보호 모드의 줄별 인용 |
| unsupported_claim | 인용한 원문의 알람·수치·단위·비교 경계 |
| length, incomplete | 생성 중단 또는 정상 종료 미확인 |
| llm_unavailable | 모델 연결 또는 응답 오류. 원문 검색은 별도로 가능 |

알람 문자열, 질의어, 인용과 수치 패턴을 비교하는 규칙이다. 동의어·복합 표·변수 간 계산·단위 환산과 문장의 의미적 타당성은 보장하지 않는다. 보류율과 오탐을 실제 모델에서 측정하고 설비 담당자가 원문을 검토한다. 설비 제어 명령의 승인 근거로 자동 사용하지 않는다.

## 인수 시험

`python -m unittest discover -s tests -p test_read_access.py -v`는 임시 발행 세대와 Chroma·FTS5, 고정 벡터와 모의 응답을 쓴다. 현장에서는 무권한·다른 프로젝트·다른 설비·구판·다른 빌드·잘못된 인용·모델 중단을 각각 직접 API, 포털, Hermes에서 재시험한다. 승인 밖 원문이나 허위 인용이 한 건이라도 표시되면 배포를 중단한다.
