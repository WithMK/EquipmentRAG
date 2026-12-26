# Windows 공통 실행기

집과 사내 PC에서 같은 소스 버전과 deploy 폴더를 사용합니다. 단일 사용자 로컬 문서 검색용입니다. 기존 서버나 발행 세대, 읽기 권한이 필요한 다중 사용자 서비스에는 적용하지 마세요. 로컬 읽기 API는 인증 없이 같은 PC에서 접근할 수 있습니다.

기본 구성은 Ollama입니다. [Qwen 27B 및 BGE-M3 GPU 구성](PHASE71_RESOURCES.md)은 외부 llama-server를 사용합니다. 이때 실행기는 Ollama나 llama-server를 시작하거나 종료하지 않습니다.

## 최초 준비

각 PC에서 전용 폴더를 만들고 그 안에 다음과 같이 배치합니다. 기존 업무용 DB나 관리형 업로드 디렉터리를 재사용하지 마세요.

```text
RagRuntime/
  EquipmentRAG/             Git 소스 또는 승인된 동일 버전의 소스
  .venv/                    Python 3.12 가상환경
  config/runtime.yaml       이 PC의 설정
  documents/                자동 등록할 파일
  models/bge-m3/            Sentence Transformers 모델
  models/KURE-Reranker-base/ 기본 리랭커. Nano 사용 시 KURE-Reranker-nano 폴더 준비
  models/ollama/            Ollama 모델 저장소 (blobs, manifests)
```

소스와 실행 폴더가 다른 위치라면 BAT 실행 전에 환경변수 `EQUIPMENT_RAG_HOME`에 실행 폴더의 절대 경로를 설정합니다. 기본값은 소스의 상위 폴더입니다. 실행 폴더를 Git에 추가하지 마세요.

인터넷이 연결된 새 PC에서는 전용 폴더에서 다음 명령으로 준비할 수 있습니다. 기존 설정이 있다면 유지합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\EquipmentRAG\requirements.txt
New-Item -ItemType Directory -Force config, documents, models
if (!(Test-Path config\runtime.yaml)) {
    Copy-Item EquipmentRAG\config\runtime.example.yaml config\runtime.yaml
}
```

폐쇄망에서는 [오프라인 반입 절차](OPERATIONS_R4.md)에 따라 승인된 소스, wheel과 모델을 준비합니다. Ollama 실행 파일은 기본 사용자 설치 위치 또는 PATH에서 찾습니다. 예시 설정의 모델은 BGE-M3, KURE-Reranker-base와 qwen2.5:7b입니다. 모델은 별도로 배치합니다. [리랭커 선택과 확인 방법](PHASE72_KURE.md)을 참고하세요.

각 PC의 runtime.yaml에서 equipment.name과 launcher.project, launcher.namespace를 지정합니다. namespace는 이 폴더 감시 전용으로 예약하고 최초 등록 후 변경하지 마세요. 문서와 색인, 모델 경로는 실행 폴더 기준입니다. 일반 폴더 스캔용 document.source_paths와 관리형 documents는 구분합니다.

## 사용과 업데이트

[관리 화면](LOCAL_UI.md)은 `deploy\Start.bat`으로 여는 탭에서 사용합니다. 별도 CLI 없이 문서 등록과 색인, 검색, 리랭커 설정, 메모리 확인과 평가를 할 수 있습니다. [VRAM 실행 프로필](PHASE77_VRAM.md)과 리랭커 설정을 저장한 뒤에는 Stop.bat과 Start.bat을 차례로 실행합니다. `--no-browser`를 사용하면 관리 탭을 열지 않습니다.

- `deploy\Start.bat`은 웹 UI(기본 18765)를 시작합니다. Ollama 구성에서는 로컬 Ollama(11445)도 시작합니다. 같은 PC에서 공통 실행기 한 개만 사용합니다.
- `documents` 바로 아래와 [세 분류 폴더](KNOWLEDGE_DOMAINS.md) `01_Work`, `02_Equipment`, `03_Reference`의 모든 하위 경로에서 MD, TXT, PDF, DOCX, XLSX, PPTX를 기본 15초 간격으로 확인합니다. [관리형 등록](MANAGED_INGESTION.md)의 10 MiB 제한을 적용합니다. 복사를 끝낸 파일을 넣으세요.
- `deploy\Index.bat`은 변경 시각과 무관하게 내용을 다시 확인하고 실패한 파일의 재시도를 요청합니다. 결과는 state/summary.json에 기록됩니다.
- 파일을 빼면 검색에서 제외되고 최신 원문은 db/ingestion에 보관됩니다. 같은 상대 경로에 다시 넣으면 복구합니다. 화면에서 수동으로 제외한 파일은 자동 등록과 전체 재색인을 건너뛰므로 문서 관리에서 직접 복구하세요. 이전 내용이 남을 수 있으므로 실패 시 로그와 상태를 확인하세요.
- `deploy\Stop.bat`으로 실행기를 종료한 뒤 데이터와 설정을 함께 백업합니다. 승인된 새 버전의 소스만 교체하고 의존성 변경을 확인한 뒤 Start.bat을 실행합니다. 각 PC의 설정과 자료는 동기화하지 않습니다. 색인 경로나 모델 등 바인딩이 달라지면 기존 등록 DB를 덮어쓰지 말고 별도 실행 폴더에서 재구축하세요.

## Phase 7.5 · 등록 전 확인과 복구

저장소 루트에서 실행합니다. `--preview`와 `--status`는 모델이나 서버를 시작하지 않습니다. 등록 DB가 없으면 빈 목록으로 시작하고, 기존 DB는 읽기 전용으로 엽니다. 이미 실행 중인 서비스의 자동 감시는 계속됩니다. 등록 전에 목록을 먼저 검토할 때는 서비스를 중지한 상태에서 미리 보세요.

| 명령 | 동작 |
| --- | --- |
| `deploy\Index.bat --preview` | 원문 해시와 적용할 메타데이터를 비교해 다음 수동 등록의 예상 목록을 표시합니다. |
| `deploy\Index.bat` | 신규·변경 파일을 등록하고 실패 건을 재시도합니다. |
| `deploy\Index.bat --status` | 등록 DB의 상태별 건수와 최근 스캔 오류를 표시합니다. |
| `deploy\Index.bat --preview --reindex` | 변경되지 않은 등록 파일까지 다시 처리할 경우의 목록을 표시합니다. |
| `deploy\Index.bat --reindex` | 관리 폴더를 동기화하고 변경 없는 활성 문서도 다시 색인합니다. 기존 코드 색인과 별도 발행 세대는 대상에서 제외합니다. |

처음 등록할 때는 일반 등록으로 충분합니다. 기존 자료에 새 축·입출력·알람 검색어를 추가하려면 재색인을 한 번 실행합니다. Nano와 Base 전환만으로는 재색인할 필요가 없습니다. 자동화에서는 `--no-browser`를 붙여 일시 정지를 건너뜁니다.

`planned`는 작업별 예상 건수이며 `submitted`는 실제 요청한 파일 수입니다. `changes`에 신규 `add`, 본문 수정 `update`, 메타데이터 변경 `metadata`, 검색 제외 `exclude`, 복구 `restore`, 재시도 `retry`, 재색인 `reindex`가 표시됩니다. 처리 중인 항목은 `busy`로 표시하므로 완료 후 다시 확인합니다. 변경 없는 `unchanged`는 건수만 집계합니다. 파일명과 오류가 들어 있는 보고서는 현장 PC에서 관리합니다.

파일 크기·Office 압축 구조·개정 충돌·복사 중 변경 등 사전 검사에 문제가 있으면 해당 회차의 등록을 보류합니다. 새 파일의 색인이 실패하면 누락된 기존 경로의 제외를 보류합니다. 파일을 수정하고 미리보기 후 일반 등록을 다시 실행하세요. 원문 추출과 임베딩은 실제 등록 시 검증됩니다. 등록은 파일 단위로 실행되므로 앞서 성공한 변경은 유지됩니다. 파일을 옮기면 새 경로 등록과 이전 경로 제외로 처리합니다.
