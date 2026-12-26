# R4 · Windows 폐쇄망 시범 운영

대상은 EquipmentRAG 0.3.0-rc.5, Python 3.12 x64, 승인된 한 설비군이다. 서비스는 기본적으로 127.0.0.1에 바인딩한다. [읽기 권한](READ_ACCESS.md)을 발행 세대와 일치시키고, 실제 설비 제어나 쓰기 권한은 부여하지 않는다. 아래 명령은 승인된 소스 루트에서 실행한다. 각 명령의 종료 코드가 0일 때만 다음 단계로 넘어간다.

## 1. 반입과 설치

1. 준비 PC에서 [반입 절차](OFFLINE_DEPLOYMENT.md)에 따라 Windows용 wheels와 검토한 로컬 모델을 준비한다. 기본 패키지는 `py -3.12 deploy/download_offline_wheels.py`로 모은다. 비전 기능을 쓸 때는 requirements-vision.txt의 추가 wheel도 준비한다. Python 설치 파일, LLM 런타임과 선택한 OCR 엔진은 별도 반입한다.
2. `py -3.12 deploy/prepare_offline_assets.py --output D:/transfer/r4`를 실행한다. 출력의 **manifest_sha256**과 소스 커밋, 아카이브 SHA-256을 승인 기록에 별도로 보관한다. 반입 매체 안의 값만 신뢰하면 변조를 탐지할 수 없다.
3. 폐쇄망에서 소스와 반입 매체를 검수한 뒤 승인된 소스의 도구를 사용한다. 아래 환경 변수에는 담당자가 별도 기록에서 대조한 소문자 SHA-256을 넣는다. 압축 해제 경로는 비어 있어야 하고 가상환경 경로는 새 경로여야 한다.

```powershell
py -3.12 deploy/reassemble_offline_assets.py --bundle-root D:/transfer/r4 --extract-to D:/assets/r4
py -3.12 deploy/install_offline.py --assets D:/assets/r4 --manifest-sha256 $env:RAG_ASSET_SHA256
py -3.12 deploy/install_offline.py --assets D:/assets/r4 --manifest-sha256 $env:RAG_ASSET_SHA256 --venv D:/env/r4
```

검증은 소스 VERSION·app 버전·반입 버전, 요구 패키지 파일, 누락·추가·변경 파일과 wheel의 직접 URL 의존성을 검사한다. 설치는 로컬 wheel만 사용하고 pip check와 기본 모듈 import를 실행한다. 비전 구성은 마지막 명령에 `--vision`을 추가한다. 실패한 설치는 격리하고 새 경로에서 재시도한다. 모델의 내용과 답변 품질은 별도 시험한다.

설정 파일에서 임베딩·재정렬 모델의 경로를 검증된 로컬 폴더로 지정한다. LLM은 승인된 로컬 주소만 사용한다. [R1 발행](INDEX_INTEGRITY.md) 또는 아래 복원 후 읽기 키를 서비스 계정에 주입한다. 예시는 별도 PowerShell 창에서 실행한다.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
D:/env/r4/Scripts/python.exe -m app serve --config config/config.local.yaml --host 127.0.0.1 --port 8765
```

## 2. 상태 진단과 취소

- `GET /health`는 프로세스와 API 버전을 확인한다. 모델을 로드하지 않으며 빈 색인에서도 200을 반환한다.
- `POST /v1/ready`는 승인된 기준 질의로 저장소와 발행 포인터, 실제 검색 결과를 점검한다. 기존 읽기 인증을 사용한다. `source_type`은 code, document, all 중 선택한다. all은 상위 5건에서 두 종류 모두 관련 근거가 필요하다. 기존 filters를 사용할 수 있다. `check_answer`는 기본 false다. true일 때는 답변 권한과 실제 LLM이 필요하며 보류된 답변은 실패로 처리한다.
- 예시 요청은 `{"query":"E-024","source_type":"all","check_answer":false}`다. 응답에는 질의·근거·키를 넣지 않는다. 200 ready는 해당 질의 범위에만 적용된다. 503 retrieval_failed는 저장소·발행 세대·모델을, missing_evidence는 기준 질의와 승인 범위를, answer_held는 생성기와 인용을 점검한다. 401·403이면 키와 권한을 확인한다.
- 취소 가능한 검색·답변·진단은 매번 새 임의 ID를 `X-Request-ID` 헤더로 전달한다. 형식은 소문자 16진수 32자다. 같은 읽기 키로 `POST /v1/cancel`에 `{"request_id":"0123456789abcdef0123456789abcdef"}`를 보내면 접수 시 202, 이미 끝났거나 다른 권한이면 404다. 중복 실행과 취소된 원요청은 409다. 인증을 끈 로컬 모드의 호출자는 하나의 그룹을 공유한다.
- 웹의 **요청 취소**는 표시를 즉시 중지한다. 서버는 대기 중 작업과 생성 전 취소를 확인하고 늦게 도착한 결과를 폐기한다. 이미 수행 중인 임베딩·모델 연산은 반환 또는 제공자 타임아웃까지 자원을 사용할 수 있다.

## 3. 72시간 동시 검색 시험

시험 PC에서 UTF-8 파일에 현장 기준 질의 하나를 저장한다. 예시 파일명은 실제 상위 5개에 있어야 하는 승인된 파일명으로 바꾼다. 읽기 인증을 사용하면 시험 프로세스에만 `EQUIPMENT_RAG_PROBE_KEY`를 주입한다. 키는 명령행과 보고서에 남기지 않는다. 먼저 60초 시험을 하고 새 출력 파일로 본 시험을 시작한다.

```powershell
D:/env/r4/Scripts/python.exe deploy/probe_service.py --query-file D:/qa/query.txt --output D:/qa/r4-72h.jsonl --source-type all --expect-file Align.cs --expect-file Align-r2.md --port 8765 --users 3 --seconds 259200 --interval 1 --timeout 120 --target-ms 2000
```

- 시작 전, 약 60초마다, 종료 시 버전·인증·준비 상태와 보호된 읽기 범위를 대조한다. 답변 경로도 진단하려면 `--check-answer`를 추가한다. 지연 시간은 예열 후 매 회 동시에 출발하는 세 사용자의 `/v1/retrieve` 응답을 측정한다. 각 회 완료 후 1초 쉰다. 생성 시간은 집계에서 제외한다.
- 마지막 JSON 행에서 final 및 passed가 true이고, users가 3, duration_s가 259200 이상, errors가 비어 있고 p95_ms가 2000 이하인지 확인한다. 중간 행만 있거나 시험이 중단되면 미완료다. 이 시험은 고정 질의를 주기적으로 실행하므로 설비별 [검색 품질](EVALUATION.md), 서비스 재시작 이력과 자원 사용 추이도 따로 확인한다.
- 장애 시 자동으로 재시작하지 않는다. 접근 권한, 원본 및 세대, 디스크 여유, 모델 가용성을 순서대로 확인한다. 재기동 후 진단부터 다시 실행한다. 설비 담당자가 버전·하드웨어·모델·세대·시험 결과·복원 기록과 근거 원문을 검토한 뒤 시범 운영을 승인한다.

**개발 환경 기록** · Linux와 ChromaDB 1.5.9, SQLite FTS5, 합성 C#·문서, 고정 3차원 임베딩, 보호된 읽기 키로 65초간 시험했다. 0.25초 간격으로 215회, 645건 성공, 오류 0건, p50 35ms, p95 55ms, p99 69ms였다. 현장 Windows, 실제 모델과 연속 운전은 별도 검증 대상이다.

## 4. 세대 백업과 복원

서버와 색인·전환 작업을 중지하고 전용 generation_root의 발행본을 사용한다. 백업에는 원문이 포함될 수 있으므로 원본과 같은 접근 제한을 적용한다. 원본과 설정, 키, 모델, 설치 파일, 관리형 업로드와 이전 세대는 별도 보존한다. 백업 대상은 현재 발행 세대 하나다. 원본·모델·색인 밖에 상위 폴더를 먼저 준비한다.

```powershell
D:/env/r4/Scripts/python.exe -m app.snapshot backup --config config/config.local.yaml --folder D:/vault/r4-001
```

출력의 manifest_sha256과 세대 ID를 분리 보관한다. 복원은 격리된 PC에서 같은 버전, 원래 절대 경로, 원본과 수정 시각, 설정·모델, 승인된 키와 세대를 재현한 뒤 실행한다. **generation_root가 이미 있으면 중단한다.** 기존 운영 폴더를 삭제하지 않는다.

```powershell
D:/env/r4/Scripts/python.exe -m app.snapshot restore --config config/config.local.yaml --folder D:/vault/r4-001 --manifest-sha256 $env:RAG_SNAPSHOT_SHA256
```

파일 해시를 확인한 후 원본·설정·저장소 대조를 거쳐 active.json을 발행한다. 대조 실패로 미발행 폴더가 남으면 격리해 원인을 조사한다. 복원 후 서비스 재시작, 준비 상태와 예상 파일명 대조까지 수행한다. 원래 경로를 재현할 수 없으면 새 세대를 구축하고 권한을 다시 승인한다.

## 5. 용량과 동시성 한계

HTTP 처리 연결은 최대 32개이며 소켓 입출력 대기 제한은 15초다. 실행과 대기를 합해 일반 검색 12개, 답변 3개까지 수용한다. 각 잠금 대기는 30초까지이며 초과 시 429와 Retry-After를 보낸다. 기본 서비스는 색인 접근을 직렬화하고 LLM 생성 중 검색 잠금을 해제한다. 생성은 한 번에 하나씩 수행한다. 생성 중 관리형 문서 쓰기가 발생하면 해당 문서 답변을 폐기하고 503으로 재시도를 요청한다.

임베딩 호출은 embedding.batch_size 단위로 분리한다. SQLite 삭제는 변수 한도에 맞춰 나누고 한 트랜잭션으로 처리한다. 발행 전까지 변경 청크와 벡터는 메모리에 남으므로 현장 최대 변경량으로 메모리 여유를 확인한다.
