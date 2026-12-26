# EquipmentRAG 설계와 신뢰성 개선 로드맵

## 판단과 적용 범위

초기 분석 기준은 [0.3.0-rc.4 · 17e8b0d](https://github.com/WithMK/EquipmentRAG/tree/17e8b0df113e5cab7fe1ec2cf4cca60299cc0350)이다.
기존 Phase 1~20 기능과 v1 API를 유지하고 R0~R4에서 검색 근거의 신뢰성과 폐쇄망
운영 조건을 검증한다. 현재 단계에서는 승인된 자료를 한 설비군에서 읽기 전용으로
사용하고 설비 담당자가 답변과 원문을 대조한다.

- **구현됨**　C#과 문서의 별도 증분 색인, 선택형 관리 업로드, 로컬 밀집 임베딩,
  Chroma와 FTS5, 순위 결합과 선택적 재정렬, CLI·웹·HTTP 질의와 인용.
- **기본 설정**　문서 색인과 시각 처리는 꺼져 있다. semantic 상위 5개가 기본이며
  sqlite_fts5를 설정한 것만으로 하이브리드 검색이 실행되지는 않는다.
- **R0**　[입력 목록과 충돌 진단, 검색 평가](EVALUATION.md#phase-r0) 및
  [합성 시험 자료](../examples/r0)를 추가한다. 색인 키, 검색 순위, 운영 DB와
  승인 절차는 R0에서 유지했다. 설치 PC의 운영 승인 여부는 R0 결과만으로 판단할 수 없다.
- **R1 구현**　[운영 절차](INDEX_INTEGRITY.md)에 따라 기존 색인에서는 충돌 차단,
  디코더 갱신과 중단 표시를 적용한다. 선택형 세대 저장소에서만 발행본 키와
  검증 후 전환·롤백을 사용한다. 실제 정전과 Windows 설비 PC에서의 검증은 남아 있다.

- **R2 구현**　[읽기 권한과 답변 보류](READ_ACCESS.md)를 추가했다. 빌드는 담당자가 발행 세대에 매핑한다. 실모델·포털·Hermes를 포함한 현장 인수 시험과 운영 승인은 별도다.

- **R3 구현**　[질의 보정과 복합 평가](EVALUATION.md#phase-r3)를 추가했다. 고정 문항 FTS 시험에서 Hit@5는 25/26, Recall@5는 33/34, 복합 Complete@5는 8/8이다. 실제 임베딩과 현장 검수 문항의 성능은 별도로 판정한다.

- **R4 개발본 0.3.0-rc.5**　[운영 절차](OPERATIONS_R4.md)에 검색·답변 준비 상태, 요청 취소와 부하 제한, 배치 처리, 오프라인 설치 검증과 백업·복원을 반영했다. 다음 단계는 Windows 현장 모델로 설치·복원과 72시간 동시 검색을 재현하고 담당자 승인을 받는 것이다.

## 분석 근거

분석 당시 Linux, Python 3.12.14, ChromaDB 1.5.9에서 기존 시험 152개가 통과했다.
임시 원본·실제 저장소와 고정 벡터로 경계 동작을 분리해 관찰했다.
아래 표의 ‘위험’은 코드 검토 결과다. 실제 사내 자료 유출이나 모델의 오류율을 뜻하지 않는다.

| 우선순위 | 관찰 또는 위험 | 해소 조건 |
|---|---|---|
| P0 · R1 소유권 | 같은 설비의 A/B 프로젝트에서 동일 document_id를 명시하자 4청크 중 3개만 남았다. A를 삭제하고 갱신하자 변경 없는 B도 검색에서 사라졌다. | 쓰기 전 기존·신규·삭제 예정 소유자를 대조하고 충돌 시 변경 0건. 새 키 적용 후 한쪽만 삭제 가능 |
| P0 · R1 정합성 | 위 실험에서 FTS만 비우자 증분 색인이 3파일을 건너뛰어 FTS 0건과 벡터 2건이 남았다. | 원본·상태·벡터·FTS의 소유자와 ID를 대조한다. 중단 후 복구하거나 해당 범위를 보류한다. |
| P0 · R1 한글 | CP949 ‘진공 센서 점검’이 일반 UTF-16 경로에서 잘못 해석됐다. C#은 별도 디코더를 쓴다. | BOM, 엄격한 UTF-8, 지정한 레거시 인코딩과 손상 파일을 구분하고 파서 변경분을 다시 색인한다. |
| P0 · R1/R2 적용 범위 | revision만 다른 두 파일이 모두 현행으로 검색됐다. 구판에 obsolete와 is_latest=false를 명시하자 현행만 남았다. | 문서 계열별 승인 현행본 1개와 적용 설비·프로젝트·SW 빌드를 검증한다. 범위 불명 시 보류한다. |
| P0 · R2 원문 보호 | 업로드 키와 사용자 조회 권한은 별개다. FTS와 로그·백업도 원문 노출 경로가 될 수 있다. | 서버가 권한 필터를 강제하고 API·캐시·구판 경로에서도 미승인 자료 노출 0건. R0에서 기본 FTS·평가 경로를 Git에서 제외한다. |
| P0 · R2 인용 | 출처 S1·S2에 모의 응답 [S99]가 단독 답변 경로에서 통과했다. | 근거 없음·상충·허위 번호·잘림은 보류한다. 수치·단위·비교 조건은 인용 원문과 대조한다. |

**P1 검색 품질**　식별자 추출에서 E-024는 인식했지만 ‘E-024는’과 ‘CheckVacuum에서’를 놓쳤다.
FTS 별칭은 ‘E-024는’을 찾았으나 ‘진공이’는 ‘진공’을 찾지 못했다.
[26문항 FTS 단독 시험](EVALUATION.md#phase-r0)의 상위 5개에서 20문항이 적중했다.
하이브리드와 실모델은 별도 측정한다. 알람 코드 경계, 현장 약어, 원문 조사와 어미,
코드 선순위 편향을 나눠 비교한다. E-024와 E-0240, 초과와 이상은 특히 구분한다.

**P1 운영 · 개선 전**　빈 모델과 색인에서도 /health는 200을 반환한다. 요청 잠금 안에서
생성이 길어지면 다른 검색과 게시가 지연될 수 있다. [Chroma 분할](CHROMA_BATCHING.md)
외에 변경 청크 전체의 메모리 사용량과 SQL 변수 한도도 시험한다.

## 모듈 경계와 이행 원칙

1. **EquipmentRAG**가 위치·메타데이터·색인·검색·근거 판정을 소유한다. 폴더와
   [관리형 업로드](MANAGED_INGESTION.md)의 원본 소유권 및 저장 위치를 구분한다.
   R0은 폴더만 검사한다. 운영 중인 수집 작업을 건드리지 않는다.
2. **EquipmentAIPlatform**은 계정·허용 범위·상태·승인·감사를 담당한다.
   [PR #11 기준](https://github.com/WithMK/EquipmentAIPlatform/pull/11) 문서 화면의
   active/latest 및 인용 검증을 유지한다. Phase 3C의 알람 코드만으로 설비가 모호하면
   서버에서 발생 설비와 허용 범위를 대조하고 근거 조회를 보류한다.
3. **Hermes·ContextManager**는 대화와 도구 선택을 담당한다. 설비 전환 시 이전 근거를
   재사용하지 않는다. **DatasetHub**는 로그 통계를 계산한다. 통계·문서 근거·가설을
   구분해 표시한다. RAG 결과만으로 설비 명령을 실행하지 않는다.
4. **개인용 옵션**은 별도 PC에서 개인 자료와 로컬 모델로 기존 문서 UI를 재사용한다.
   원본·Chroma·FTS·상태·업로드·로그·백업과 LLM 주소를 전부 분리한다.
   포트나 --chroma-path 하나만 변경해서는 분리되지 않는다. 사내 자료를 반출하지 않는다.

## 단계별 개발과 승인 조건

개발자 1명과 설비 담당자 검수, 시험 PC와 모델 확보를 가정한 8~12주 추정이다.
하드웨어 조달·조직 보안 심사는 별도로 계산한다.

| 단계 | 기간 | 구현 | 다음 단계의 근거 |
|---|---|---|---|
| R0 기준선 | 1주 | 설정·모델·문서·질문 지문과 충돌 기록, 합성 기준선 재현, 현장 질문 수집 | 합성 실패 목록 고정, 승인된 사내 사본에서 모델별 결과와 미해결 문제 기록 |
| R1 색인 무결성 | 2~3주 | 식별자 사전 차단, 인코딩, 발행본 키, 상태 대조와 세대 교체 | 충돌 시 무변경, 중단 복구 및 롤백, 누락·고아 ID 0건 |
| R2 근거와 권한 | 2~3주 | 설비 매핑, 읽기 권한 강제, 관련성·인용·보류 사유와 포털 연동 | 직접 API·포털·Hermes의 금지 범위 노출과 허위 인용 0건. 생성 장애 시 원문 검색 유지 |
| R3 설비 검색 | 1~2주 | 식별자와 한국어 보정, 자료별 후보 균형, 필요 시 재정렬 | 고정 평가에서 Hit@5 ≥ 95%, Recall@5 ≥ 90%, 복합 질문 Complete@5 ≥ 90% 목표 |
| R4 폐쇄망 시범 | 2~3주 | 준비 상태, 부하·취소·배치, 오프라인 설치와 복원, 버전 일치 | Windows에서 72시간 연속 시험, 예열 후 3명 동시 검색 p95 2초 목표, 담당자 승인 |

### R1의 첫 변경 순서

- **충돌 차단**　현재 키의 대소문자 정규화를 그대로 써서 dry-run과 실제 작업 모두
  쓰기·삭제 전 검사한다. 이름 변경, 기존 충돌 후 한쪽 삭제, 겹친 루트까지 포함한다.
- **디코딩**　CP949 짝수·홀수 바이트, BOM과 비표준 파일을 시험한다.
  읽기 실패를 원본 삭제로 해석하지 않는다.
- **복구**　읽기 전용 대조부터 도입한다. 논리 문서 계열과 불변 발행본을 분리하고
  설비·프로젝트·수집 경로·원본 키·개정·청크 순번으로 새 세대를 만든다.
  벡터 쓰기 후, FTS 쓰기 후, 상태 게시 전에 강제 종료한다. 검증 완료 때만 전환하고
  실패하면 이전 세대의 설정·상태·두 저장소를 함께 복원한다.

**P2 선택 과제**　경량 C# 파서는 시험에서 식 본문·한글 메서드와 오버로드 서명에
한계를 보였다. 실제 누락에 따라 Roslyn 기반 커밋·빌드·호출 관계, 표·혼합 PDF 위치,
승인된 조치 사례를 선택적으로 추가한다. 생성 응답을 자동으로 정답에 편입하지 않는다.

---

## 기존 Document RAG Phase 1 설계 기록

## Constraints

- Preserve the existing C# indexer, search CLI, RAG service defaults, and tests.
- Keep code and document parsing, chunking, state, and collections separate.
- Reuse the local BGE-M3 embedding service, persistent ChromaDB wrapper, and LLM clients.
- Keep runtime operation offline and do not commit real documents, source, models, indexes, or credentials.

## Architecture

```text
DOCX / text PDF / Markdown / TXT
  -> document scanner and format parser
  -> NormalizedDocument
  -> heading-aware DocumentChunker
  -> BGE-M3
  -> document_chunks collection
  -> DocumentRetriever
  -> optional RagService answer generation
```

The existing code path continues to use `ChunkMetadata` and the configured code
collection. The ChromaDB wrapper accepts a metadata codec type so the new
`DocumentChunkMetadata` can use the same persistence and query implementation.

## Delivery steps

1. Add typed document source, normalized block, chunk, and metadata models.
2. Add optional document configuration without changing existing `AppConfig` callers.
3. Generalize Chroma metadata serialization while retaining code defaults.
4. Add DOCX, text PDF, Markdown, and TXT parsers plus a parser registry.
5. Add structural document chunking with heading paths and bounded fallback splitting.
6. Add a lazy, incremental document indexer and separate state manifest.
7. Add a library-first document retrieval interface and document search CLI.
8. Extend `RagService` with an opt-in document source type.
9. Add regression, parser, chunker, indexer, retrieval, and RAG tests.
10. Update configuration, usage, dependencies, and offline wheel guidance.

## Deferred work at Phase 1

XLSX, PPTX, OCR, vision, hybrid keyword search, reranking, Roslyn, orchestration,
and document generation remain outside this phase. The normalized block schema
retains table, page, slide, and sheet fields so those formats can be added later.
