# Office Document RAG implementation plan

## R0~R4 검수 계획

[통합 로드맵](DOCUMENT_RAG_PLAN.md)의 별도 검수 범위다. 아래 영문 계획은 최초 구현 당시의 범위다.

- R0에서는 합성 MD와 C#을 기본 회귀 자료로 둔다. 현장 100문항 중 10건은 실제 승인한
  PDF 페이지, PPTX 슬라이드·노트, XLSX 시트·셀 범위와 DOCX 표의 위치를 기록한다.
  기본 합성 점수에는 이 형식들이 포함되지 않는다.
- R1에서는 본문과 보조 메타데이터 수정, 동일 이름의 다른 개정, 손상된 문서를
  구분하고 누락된 원본을 무조건 삭제하지 않는지 검증한다.
- R2~R3에서는 표 머리글·단위·수식과 저장된 값, 슬라이드와 페이지 출처를 대조한다.
  텍스트가 있는 PDF에 섞인 그림과 차트 추세는 별도 검수하며 원문이 부족하면 보류한다.
- R4에서는 Windows 오프라인 환경의 한국어 OCR 언어팩, 처리 시간과 복원 후 원문 위치를 확인한다.

## Scope

Add native `.pptx` and `.xlsx` extraction to the existing Document RAG without
changing Code RAG defaults or the `document_chunks` collection contract.

## Design

1. Normalize slides, sheets, tables, notes, values, and formulas into
   `DocumentBlock` instances.
2. Extend chunk traceability with an optional Excel `cell_range` while retaining
   backward compatibility with existing Chroma metadata.
3. Register both parsers in the shared parser registry and configuration examples.
4. Reuse incremental indexing so file or sidecar changes trigger only the affected
   document.
5. Surface slide, sheet, and cell range in search and grounded-answer sources.
6. Validate with real generated PPTX/XLSX containers and the full regression suite.

## Deferred

OCR, picture analysis, chart semantics, Excel calculation, legacy `.ppt`/`.xls`,
hybrid retrieval, reranking, and context orchestration remain separate phases.
