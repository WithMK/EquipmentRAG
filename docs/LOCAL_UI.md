# EquipmentRAG Local UI

폐쇄망 PC에서 브라우저로 설비 문서와 코드를 검색합니다. 화면은 로컬 API와 같은 프로세스에서 제공하며 별도 웹 서버나 Node.js가 필요하지 않습니다.

## Phase 7.6 관리 화면

[Windows 실행 환경](WINDOWS_LAUNCHER.md)을 준비한 다음 `deploy\Start.bat`을 더블클릭합니다. 실행기가 연 탭에서 문서 관리가 먼저 열립니다. 이미 서버가 실행 중이라면 같은 파일을 다시 실행해 관리 탭을 열 수 있습니다.

| 메뉴 | 사용 방법 |
| --- | --- |
| 문서 관리 | **문서 추가**에서 Work, Equipment, Reference 중 하나를 고르고 파일을 등록합니다. 파일명, 개정, 영역, 상태로 찾고 한 건씩 재색인, 검색 제외, 복구, 재시도할 수 있습니다. |
| 색인 현황 | **변경 미리보기**로 예정 작업을 확인하고 **변경 반영 · 실패 재시도**를 실행합니다. 전체 재색인은 감시 폴더 내 활성 문서에 적용합니다. |
| 지식 검색 | **근거만 검색**으로 출처를 확인합니다. 답변을 생성하려면 설정한 LLM 서버가 실행 중이어야 합니다. |
| 모델 관리 | BGE-M3와 리랭커의 실행 장치, 로딩 횟수, 메모리 부족과 CPU 전환 여부를 확인합니다. KURE Nano, Base, 끄기 중 하나와 리랭커 실행 장치를 저장합니다. |
| 시스템 현황 | PC의 RAM, CUDA 사용 시 GPU 메모리와 RAG 프로세스 예약량, LLM 토큰 예산을 확인합니다. 최근 입력과 출력 토큰 수는 모델 서버가 반환한 경우에 표시합니다. |
| 품질 평가 | **모의 식별자 12문항**은 임시 문서와 키워드 검색을 사용합니다. 현장 시험은 현재 색인과 [평가용 JSONL](PHASE7_QUALITY.md)을 사용합니다. 현재 설정으로 실행하거나 Hybrid와 재정렬 결과를 비교합니다. |

### 처음 시험할 때

1. 문서가 없어도 **품질 평가**에서 모의 시험을 실행할 수 있습니다. 이 결과는 BGE-M3, KURE 또는 LLM 성능을 측정하지 않습니다.
2. Nano를 먼저 시험하려면 [모델 파일](PHASE72_KURE.md)을 준비하고 **모델 관리**에서 Nano와 실행 장치를 선택해 저장합니다. 배포 예제의 기본값은 Base GPU입니다. 현재 설정과 다음 시작 설정을 확인한 뒤 `deploy\Stop.bat`, `deploy\Start.bat` 순으로 실행합니다. 리랭커만 바꾸는 경우 재색인은 필요 없습니다.
3. **문서 관리**에서 설비 사양서 한 건을 Equipment에 추가합니다. 색인 완료 후 **지식 검색**에서 원문에 실제로 있는 축 번호나 부품 형번을 검색해 출처를 확인합니다.
4. 현장 평가에는 UTF-8 JSONL 한 파일을 사용합니다. 최대 512 KiB, 1~100줄입니다. 실행 중 임시 파일로 읽고 종료 시 지웁니다. 최근 평가와 실패 진단은 서버 메모리에만 남습니다. **공유용 집계 저장**은 질문이나 개별 근거를 제외한 집계 JSON을 내려받습니다.

### 문서와 접근 범위

- 한 번에 10 MiB 이하의 MD, TXT, PDF, DOCX, XLSX, PPTX 한 파일을 추가합니다. 같은 이름의 원문을 덮어쓰지 않습니다. 여러 파일은 감시 폴더에 직접 복사합니다. 코드는 기존 코드 색인을 사용합니다.
- **검색 제외**는 파일을 지우지 않습니다. 자동 감시와 전체 재색인 때에도 수동 제외 상태를 유지합니다. 복구할 때는 원래 경로에 있는 최신 파일을 사용합니다.
- 미리보기 중에도 자동 감시는 계속됩니다. 최초 등록 전에 변경 목록을 검토하려면 서비스를 중지한 상태에서 `deploy\Index.bat --preview`를 사용하세요.
- 단일 사용자용 로컬 실행기만 관리 요청을 받습니다. 실행기가 연 탭은 90초 안에 일회용 시작 키를 사용해 세션을 발급받습니다. 같은 탭에서 새로고침할 수 있습니다. 실행기를 재시작하면 이전 세션은 만료됩니다. 주소만 직접 연 새 세션에는 검색 기능만 제공됩니다.

## 검색 전용 서버 시작

```powershell
python -m app serve `
  --config config\config.local.yaml `
  --host 127.0.0.1 `
  --port 8765
```

Browser에서 다음 주소를 엽니다.

```text
http://127.0.0.1:8765/
```

화면을 여는 것과 Health Check만으로는 Embedding 모델이나 LLM이 로드되지 않습니다.
첫 검색 시 필요한 Retrieval Service가 초기화됩니다.

## 제공 기능

- 코드와 문서를 함께 검색하거나 한 종류만 선택
- LLM을 사용하는 답변 생성과 LLM 없는 근거 검색 전환
- Top-K 지정
- Unit, 문서 종류, Revision Filter
- Class, Method Filter
- 근거의 File, Score, Line, Section, Page, Slide, Sheet와 Cell 범위 표시
- 필요할 때만 Source 원문 표시
- 답변 Clipboard 복사
- 좁은 화면을 위한 반응형 Layout과 Keyboard Label

답변과 Source 내용은 HTML로 해석하지 않고 일반 Text로 표시하므로 문서나 Source에
포함된 Script가 실행되지 않습니다.

## 보안 특성

- 모든 CSS와 JavaScript는 Repository 내부 정적 파일 사용
- 외부 CDN, Font, Analytics 및 원격 이미지 요청 없음
- Content Security Policy에서 Script, Style과 Network 연결을 현재 Origin으로 제한
- `Cache-Control: no-store`, `nosniff`, Frame 차단 Header 적용
- 검색 전용 서버는 관리 API를 제공하지 않으며 관리 탭에서도 임의 명령은 실행할 수 없음
- 기본 Loopback 바인딩으로 같은 PC에서만 접근

`--allow-remote`는 UI 인증을 추가하는 옵션이 아닙니다. API와 UI 자체에는 로그인과
TLS가 없으므로 다른 PC에 직접 노출하지 않습니다. 원격 사용이 필요하면 사내 Reverse
Proxy에서 사용자 인증, TLS, 접근 범위와 Log 정책을 적용해야 합니다.

## 운영 확인

화면 상단 상태가 `로컬 연결 정상`인지 확인합니다. 오류가 표시되면 다음 순서로
점검합니다.

1. `python -m app status --config config\config.local.yaml`
2. `Invoke-RestMethod http://127.0.0.1:8765/health`
3. Browser 주소와 실행 Port 일치 여부
4. 검색 시에만 오류가 발생하면 Embedding 모델과 ChromaDB Index 상태
5. 답변 생성에서만 오류가 발생하면 llama.cpp 또는 Ollama 상태

실제 설비 화면 캡처나 질문 결과에는 내부 정보가 포함될 수 있으므로 외부 전송 전에
사내 보안 기준을 적용합니다.
