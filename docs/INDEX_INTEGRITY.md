# Phase R1 · 폴더 색인 무결성과 복구

기존 설정은 증분 색인을 유지한다. 운영 데이터를 새 형식으로 자동 변환하지 않는다.
새 세대 기능은 전용 설정에서 선택한다. 폴더 색인과 관리형 업로드의 저장소를 분리한다.
모든 명령은 EquipmentRAG 저장소 루트의 Python 환경에서 실행한다.

## 기존 설정에서 바뀌는 동작

- 문서 키는 설비명, document_id, 청크 순번으로 구성된다. 프로젝트·개정이 달라도
  같은 설비의 ID가 대소문자만 다르면 충돌한다. 입력 전체와 이전 상태의 소유자를
  먼저 대조한다. 변경 없는 파일, 삭제 예정 파일, 이전 상태 자체의 중복도 포함한다.
  관리형 업로드 전용 ID인 upload- 뒤 64자리 16진수는 폴더에서 사용할 수 없다.
- 현재 소유자가 바뀌는 파일 이동도 기존 형식에서는 중단한다. 이전 경로를 복원해
  원인을 조사하거나 아래 새 세대에서 다시 만든다. --full도 충돌 검사를 우회하지 않는다.
  통합 index는 문서 입력을 먼저 검사한다. 기존 방식의 코드·문서 갱신은 여전히
  각각의 작업이다. 함께 전환해야 한다면 세대 기능을 쓴다.
- 코드와 문서 폴더 순회 중 접근 오류가 나면 삭제 전에 중단한다. 실제 증분 실행은
  건너뛸 청크가 FTS에 남아 있는지 확인한다. 저장 도중 종료되면 Chroma 폴더에
  .code-index.pending 또는 .document-index.pending이 남는다. 신규 검색과 답변은
  해당 자료에 대해 HTTP 503을 반환한다. 쓰기 시도도 중단한다. 이 표시는 자동으로
  지우지 않는다. 이전 백업 전체 복원 또는 새 세대 재구축으로 복구한다.
- TXT와 MD는 BOM 우선, 엄격한 UTF-8, CP949 순으로 읽는다. BOM이 없는 UTF-16은
  문서별 보조 파일에 인코딩을 명시한다. 예를 들어 Manual.txt.metadata.yaml에
  `encoding: utf-16-le`를 기록한다. 허용값은 auto, utf-8, cp949, utf-16-le,
  utf-16-be다. 여러 방식으로 유효한 바이트열은 자동 판단에 한계가 있으므로
  알려진 형식은 명시한다. 손상된 BOM 입력이나 NUL이 남은 본문은 거부한다.
  TXT 전체가 제목으로만 해석되면 본문을 보존한다. 기존 청크가 있는 문서가 빈
  결과로 바뀌면 원본과 OCR 설정을 확인한다.
- **첫 실행 주의**　문서 설정 지문에 디코더 버전과 키 형식이 추가됐다. 이전 버전의
  문서 색인은 전체 재색인 대상으로 표시된다. 운영 사본을 보존하고 먼저 dry-run과
  별도 경로에서 검증한다. 관리형 업로드의 기존 자료는 별도 재색인 절차를 따른다.

## 중지된 기존 색인 확인

작업자와 API를 멈추고 승인된 일관된 백업을 확보한다. 원본·보조 파일, Chroma 폴더의
상태 JSON, FTS DB와 WAL, 현재 설정, 모델 버전을 함께 보존한다. 진단에는 ChromaDB
1.5 계열과 SQLite FTS5가 필요하며 임베딩 모델과 LLM은 로드하지 않는다.

```powershell
$old = 'D:/RagSite/config/site.yaml'
python -m app baseline --config $old
python -m app index --config $old --dry-run
python -m app check-index --config $old --source-type all
```

check-index는 원본에서 파일 목록과 해시를 읽고 임시 복사본에서 두 DB를 연다.
Chroma 전체와 FTS를 한 번 더 담을 여유 공간이 필요하다. TEMP와 TMP는 원문을
보관할 수 있는 사내 접근 제한 경로를 사용한다. 강제 종료 후 임시 복사본 잔존 여부도
점검한다. 네트워크 공유 경로와 쓰기 중인 DB의 일관성을 보장하지 않는다.

| 결과 | 해석 |
|---|---|
| 0, ok=true | 선택한 범위와 설정의 대조 통과 |
| 1, ok=false | counts에서 원인별 건수, samples에서 최대 20개 경로·ID 확인 |
| 2 | 설정, 상태, DB, 모델 또는 입력을 열 수 없거나 명령을 안전하게 수행할 수 없음 |
| settings_changed / source_changed / source_set_changed | 모델·파서 설정 또는 원본이 색인 시점과 다름. 정상적인 개정일 수도 있음 |
| missing_vector / missing_fts / orphan_vector / orphan_fts | ID 누락 또는 상태에 없는 데이터. 건수가 같아도 실패 가능 |
| owner_mismatch / fts_mismatch / seal_mismatch | 경로·순번·파일 해시, 본문·검색용 필드 또는 세대 검증 기록이 다름 |
| incomplete_write | 미완료 쓰기. 원인 확인 전 서비스 재개 금지 |

이 검사는 ID와 소유권, 문서 내용 해시, 저장소 간 본문·메타데이터를 대조한다.
임베딩 값의 수학적 정확도나 검색 품질은 [별도 평가](EVALUATION.md)한다.
기존 저장소에서 관리형 upload ID와 다른 설비의 독립 자료는 고아 판정에서 제외한다.
관리형 이력은 [수집 작업 복구 절차](MANAGED_INGESTION.md)를 사용한다.

## 새 세대 만들기와 전환

1. 기존 설정과 같은 디렉터리에 별도 YAML을 복사한다. 경로를 절대 경로로 확인한다.
   원본과 모델, 기존 색인 경로 밖의 전용 로컬 디스크에 **최상위 설정**을 추가한다.

```yaml
generation_root: D:/RagSite/generations
```

2. 새 세대는 원본에서 전체를 다시 만든다. ID는 폴더 채널·설비·프로젝트·문서 ID·
   개정·원본 상대 경로·파일 해시·청크 순번을 포함한다. 같은 ID라도 다른 프로젝트는
   독립 보존된다. 같은 설비·프로젝트에 여러 개정이 있으면 공통 document_id,
   서로 다른 revision, 정확히 하나의 active이면서 is_latest=true인 현행본을 지정한다.
   구판은 obsolete와 is_latest=false로 명시한다. ID가 서로 다르면 별도 계열로 보므로
   계열 자체는 담당자가 정해야 한다. 승인과 SW 적용 범위 검사는 R2에서 다룬다.
3. 문서 전용은 아래 all을 document로 바꾼다. 선택한 종류가 비었거나 본문이 없는
   문서가 있으면 전환을 거부한다. 두 유형 모두 필요하면 한 번에 all로 만든다.
   단일 유형 세대는 다른 유형을 상속하지 않는다.

```powershell
$cfg = 'D:/RagSite/config/versions.yaml'
python -m app baseline --config $cfg --source-type all
if ($LASTEXITCODE -ne 0) { throw '입력 확인 필요' }
$result = python -m app generation build --config $cfg --source-type all
if ($LASTEXITCODE -ne 0) { throw '새 세대 생성 실패' }
$id = ($result | ConvertFrom-Json).id
$id
```

4. 생성 시 임의의 새 ID 폴더에 chroma, lexical.db 및 상태를 만든다. 검증을 마친
   후보에만 sealed.json이 생긴다. 생성은 기존 active.json을 바꾸지 않는다.
   출력된 ID와 청크 수를 검토한 뒤 서비스를 중지하고 선택한 후보를 전환한다.

```powershell
python -m app generation activate --config $cfg --id $id
if ($LASTEXITCODE -ne 0) { throw '기존 세대 유지, 후보 확인 필요' }
python -m app check-index --config $cfg
if ($LASTEXITCODE -ne 0) { throw '전환 후 검증 실패' }
python -m app status --config $cfg --json
```

5. 전환은 원본과 후보를 다시 검증한다. 동시 전환은 로컬 파일 잠금으로 제한하며
   active.json 하나를 원자적으로 교체한다. **새 설정으로 서비스를 재시작해야 반영된다.**
   프로세스는 설정을 읽을 때 선택한 세대를 유지한다. 검색 중 각 요청이 DB 전체를
   대조하지는 않는다. 운영 중의 외부 변경은 서비스를 중지하고 check-index로 진단한다.
   활성 세대에 index, --chroma-path 재지정, 관리형 업로드를 적용하지 않는다.
   자료 변경은 새 세대 생성과 전환으로 반영한다.

## 복구 훈련

- 최초 전환 전에는 원래 설정과 백업이 복귀 대상이다. 첫 활성화에는 previous가 없다.
- 두 번째 전환부터 직전 세대의 상태·설정·두 저장소를 검증해 복귀한다. 현재 원본은
  이미 달라졌을 수 있으므로 rollback은 봉인된 상태를 기준으로 한다. 모델·설정이
  달라졌다면 그 세대와 맞는 설정과 모델도 복원한다. 복귀 후 check-index에서
  현재 원본과의 차이가 표시될 수 있다. 원문·승인 상태를 재확인하고 재시작한다.

```powershell
python -m app generation rollback --config $cfg
python -m app status --config $cfg --json
```

- 원본이 신뢰 가능하고 기존 색인에 누락이 있다면 새 ID로 build와 activate를 다시
  수행한다. 미완료 세대를 이어 쓰거나 운영 DB에서 일부 행을 수동 삭제하지 않는다.
  이전·미완료 세대는 자동 삭제하지 않는다. 보관 기간과 디스크 사용량을 관리한다.
- 자동 시험은 실제 Chroma와 SQLite, 고정 임베딩으로 벡터 기록 후, FTS 기록 후,
  전환 직전의 자식 프로세스를 종료한다. 이전 포인터와 근거가 유지되는지 확인한다.
  실제 정전과 Windows 현장 장비에서의 복원 시험은 별도로 실시한다.
