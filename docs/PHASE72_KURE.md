# Phase 7.2 · BGE-M3와 KURE 리랭커 운영

BGE-M3가 기존 색인에서 후보를 찾고 KURE가 질문과 후보 본문을 함께 읽어 순위를 조정합니다. [Qwen 27B 32K 설정](../config/qwen27b-32k.example.yaml)은 벡터, 정확 일치, SQLite FTS5 검색을 결합한 후 재정렬합니다. 기존 검색 점수와 재정렬 점수의 가중치는 각각 0.5입니다. Qwen 설정과 색인 구조는 유지됩니다.

## 선택과 전환

실행 폴더의 `config/runtime.yaml` 또는 실제 사용하는 YAML의 기존 `search` 항목을 수정합니다. 아래는 새 기본값입니다.

```yaml
search:
  reranker: base
  reranker_device: cuda:0
  reranker_precision: bfloat16
  reranker_cpu_fallback: true
  reranker_weight: 0.5
```

| 선택값 | 기본 모델 폴더 | 시작 배치 |
| --- | --- | ---: |
| `base` | `models/KURE-Reranker-base` | 2 |
| `nano` | `models/KURE-Reranker-nano` | 8 |
| `"off"` | 리랭커 사용 안 함 | — |

`reranker: nano`처럼 한 줄만 바꾸고 EquipmentRAG를 재시작합니다. 모델 교체에 문서 재임베딩이나 Chroma·FTS5 색인 재생성이 필요하지 않습니다. Qwen 서버도 그대로 둡니다. 실행 중 요청별 모델 교체는 지원하지 않습니다.

- 신규 설정은 Base GPU를 선택합니다. 이전 YAML에 `reranker`가 없으면 종전의 `reranker_model_path` 경로 또는 비활성 상태를 유지합니다. 전환할 때는 기존 경로 항목을 삭제하고 위 설정을 반영합니다. 두 선택 방식을 동시에 지정할 수 없습니다.
- `reranker_models_dir`로 두 KURE 폴더의 상위 경로를 지정할 수 있습니다. 상대 경로는 설정 폴더의 상위 폴더를 기준으로 해석합니다. 구형 사용자 모델은 직접 경로 방식을 그대로 쓸 수 있습니다.
- `reranker_batch_size`를 지정하면 두 모델에서 그 값을 사용합니다. 생략하면 표의 시작값이 적용됩니다. `reranker_max_length`는 질의와 후보를 합친 최대 입력 토큰 수이며 기본값과 상한은 8,192입니다.
- `reranker_device`는 `cuda:0`, `cuda`, `cpu` 등을 받습니다. CUDA 정밀도는 `bfloat16`, `float16`, `float32`, `auto`를 지원합니다. CPU에서는 체크포인트의 자료형을 사용합니다. `reranker_weight: 0`이면 모델을 로딩하지 않습니다.

## 폐쇄망 준비

[오프라인 설치 절차](OFFLINE_DEPLOYMENT.md)에 따라 BGE-M3와 사용할 KURE 모델의 전체 로컬 폴더를 준비합니다. 두 모델 사이를 전환하려면 두 폴더 모두 필요합니다. Base는 `modules.json`, `chat_template.jinja`, `1_LogitScore/config.json`과 토크나이저도 필요합니다. 실행 중 외부 모델을 다운로드하거나 원격 코드를 신뢰하지 않습니다.

소스와 같은 버전의 `requirements.txt` 또는 `requirements-offline.txt`로 wheel을 다시 준비합니다. 기존 환경의 낮은 버전에 주의하세요. 이 프로젝트는 Sentence Transformers 5.6.1 이상 6 미만, Transformers 5.14.1 이상 6 미만을 사용합니다. RTX 5090용 CUDA를 지원하는 PyTorch 빌드도 확인합니다. `status`는 폴더 존재 여부를 점검하며 실제 로딩은 아래 시험에서 확인합니다.

모델 배포처 · [KURE-Reranker-base](https://huggingface.co/nlpai-lab/KURE-Reranker-base) · [KURE-Reranker-nano](https://huggingface.co/nlpai-lab/KURE-Reranker-nano) · [BGE-M3](https://huggingface.co/BAAI/bge-m3)

## 메모리와 실패 처리

- `embedding.vram_limit_mib: 6144`는 같은 GPU의 BGE-M3와 KURE가 **합쳐서** 사용하는 PyTorch 할당기 한도입니다. 다른 프로세스의 llama.cpp, 드라이버와 화면 출력 메모리는 별도입니다. 더 낮은 기존 한도를 높이지 않습니다.
- 색인과 문서·코드·통합 검색은 동일한 실행 설정에서 각 모델을 한 번만 불러옵니다. GPU 로딩과 추론을 직렬화합니다. 관리 대상 프로세스는 장치 번호별 OS 잠금을 공유합니다. 두 모델 중 하나가 CPU로 이동해도 다른 모델의 잠금은 유지됩니다. [잠금 범위와 Qwen 설정](PHASE71_RESOURCES.md)을 참고하세요.
- CUDA 메모리가 부족하면 실제 배치를 절반씩 줄이고 전체 입력을 같은 순서로 재시도합니다. 한 건도 처리할 수 없거나 로딩 중 메모리가 부족하면 문제가 발생한 모델만 CPU로 전환합니다. CUDA를 사용할 수 없거나 다른 프로세스가 점유한 경우도 동일합니다. CPU 전환을 끈 모델은 오류를 반환합니다.
- 축소 배치와 CPU 전환은 해당 인스턴스가 유지되는 동안 지속됩니다. Base를 임의로 Nano로 바꾸지 않습니다. 모델 파일 누락, 손상, 비정상 점수는 오류로 처리합니다.
- 알람 번호만 입력하고 일치하는 후보가 없으면 재정렬을 생략합니다. 예를 들어 `E-731`만 있는 자료에 `E-7310`을 질의하면 근거 없음으로 반환합니다.

## 확인 방법

운영 DB를 건드리지 않고 실제 모델을 확인하려면 저장소 루트에서 아래 명령을 실행합니다. 같은 GPU를 점유하는 다른 EquipmentRAG는 종료하고, 함께 사용할 Qwen 서버는 평소 설정으로 유지합니다.

```powershell
$cfg = 'D:/RagRuntime/config/runtime.yaml'
python -m app status --config $cfg --json
python -m examples.phase7.kure --config $cfg --reranker base --require-gpu
python -m examples.phase7.kure --config $cfg --reranker nano --require-gpu
```

각 시험은 [기존 모의 문항 12개](../examples/phase7/cases.jsonl)와 임시 Chroma·FTS5 색인을 사용합니다. LLM은 호출하지 않습니다. `failed_checks`가 비어 있어야 합니다. `--require-gpu`는 CPU 전환 또는 GPU 한도 미적용을 실패로 표시합니다. CPU 시험은 이 옵션을 생략합니다. 이 작은 합성 자료는 현장 정확도와 처리속도를 대표하지 않습니다.

실행 중인 공통 실행기는 실제 검색 후 다음 명령으로 확인합니다. 보호 모드에서는 해당 경로를 공개하지 않습니다.

```powershell
$r = Invoke-RestMethod http://127.0.0.1:18765/v1/resources
$r.embedding
$r.reranker
nvidia-smi
```

각 모델의 `load_count`, `device`, `batch_size`, `oom_count`, `fallback`을 확인합니다. 정상 GPU 실행에서는 각 로딩 횟수가 1이며 CPU 재로딩 시 증가합니다. 같은 GPU에서 `allocated_mib`, `reserved_mib`, `peak_reserved_mib`는 두 항목에 표시된 동일 프로세스 통계이므로 한 번만 집계합니다.

실제 승인된 시험 색인에서 다음과 같이 [평가](PHASE7_QUALITY.md)합니다. 파일을 덮어쓰지 않으므로 새 결과명을 사용합니다. 명령행의 `--reranker`는 해당 실행에만 적용됩니다. `status`, `search`, `ask`, `chat`, `serve`, `evaluate`, `quality`에서 지원합니다.

```powershell
$set = 'D:/RagLab/evaluation/approved.jsonl'
python -m app quality --config $cfg --dataset $set --modes hybrid reranked --reranker base --warmup --output base.json --table
python -m app quality --config $cfg --dataset $set --modes hybrid reranked --reranker nano --warmup --output nano.json --baseline base.json --table
```

두 결과의 `profiles.reranked.reranker`에서 장치와 배치를 확인한 뒤 필수 근거 유지율, 보류 판정, 순위 하락 문항과 응답 시간을 비교합니다.
