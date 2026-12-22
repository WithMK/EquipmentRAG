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

- `deploy\Start.bat`은 로컬 Ollama(11445)와 웹 UI(기본 18765)를 시작합니다. 같은 PC에서 공통 실행기 한 개만 사용합니다.
- `documents` 바로 아래와 [세 분류 폴더](KNOWLEDGE_DOMAINS.md) `01_Work`, `02_Equipment`, `03_Reference`의 모든 하위 경로에서 MD, TXT, PDF, DOCX, XLSX, PPTX를 기본 15초 간격으로 확인합니다. [관리형 등록](MANAGED_INGESTION.md)의 10 MiB 제한을 적용합니다. 복사를 끝낸 파일을 넣으세요.
- `deploy\Index.bat`은 변경 시각과 무관하게 내용을 다시 확인하고 실패한 파일의 재시도를 요청합니다. 결과는 state/summary.json에 기록됩니다.
- 파일을 빼면 검색에서 제외되고 최신 원문은 db/ingestion에 보관됩니다. 같은 상대 경로에 다시 넣으면 복구합니다. 이전 내용이 남을 수 있으므로 실패 시 로그와 상태를 확인하세요.
- `deploy\Stop.bat`으로 실행기를 종료한 뒤 데이터와 설정을 함께 백업합니다. 승인된 새 버전의 소스만 교체하고 의존성 변경을 확인한 뒤 Start.bat을 실행합니다. 각 PC의 설정과 자료는 동기화하지 않습니다. 색인 경로나 모델 등 바인딩이 달라지면 기존 등록 DB를 덮어쓰지 말고 별도 실행 폴더에서 재구축하세요.
