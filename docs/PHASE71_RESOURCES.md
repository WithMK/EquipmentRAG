# Phase 7.1 · RTX 5090 한 대에서 Qwen 27B와 BGE-M3 운영

[예시 설정](../config/qwen27b-32k.example.yaml)은 Qwen 서버 한 개와 검색·색인용 EquipmentRAG 한 개를 가정한다. 기존 설정에는 새 옵션이 필요 없다.

| 항목 | 시작값 | 적용 범위 |
| --- | --- | --- |
| Qwen 27B | 32,768토큰, 슬롯 1개 | 기존 llama-server를 API로 호출 |
| BGE-M3 | `cuda:0`, FP16, 배치 4 | 리랭커와 합산한 PyTorch 할당 한도 6,144 MiB |
| 답변 | 최대 4,096토큰 | 한도 내에서 요청별로 더 작게 지정 가능 |
| 여유 | 1,024토큰 | 템플릿과 부가 입력 오차 대비 |
| 리랭커 | Base GPU, BF16, 배치 2 | [Phase 7.2 설정과 Nano 전환](PHASE72_KURE.md) |

## 적용

1. [Windows 공통 실행기](WINDOWS_LAUNCHER.md)의 전용 실행 폴더와 로컬 BGE-M3와 선택한 KURE 모델, CUDA 지원 PyTorch를 준비한다. 신규 설치는 예시 설정을 실행 폴더의 `config/runtime.yaml`로 복사한다. 기존 설치는 장비명, 프로젝트, 저장소와 경로를 유지하고 `embedding`, `llm` 및 [리랭커 설정](PHASE72_KURE.md)을 반영한다.
2. 기존 Qwen 프로세스가 있다면 그대로 사용한다. 실행 중인 서버가 없을 때만 아래 예시로 시작한다. 파일명과 별칭은 실제 설치와 맞춘다. 공통 실행기는 `http://127.0.0.1:8000/v1`에 연결하며, 이 모드의 시작·종료 명령은 외부 LLM을 제어하지 않는다.
3. `deploy\Start.bat`으로 실행한다. 일반 API는 `python -m app serve --config <설정 경로>`를 사용한다. 두 방식 중 하나만 실행한다.

```powershell
.\llama-server.exe -m "D:\Models\Qwen3.8-27B-UD-Q5_K_XL.gguf" --alias Qwen3.8-27B --host 127.0.0.1 --port 8000 -ngl 99 -c 32768 -np 1
```

## GPU 확인

코드, 문서, 통합 검색과 색인은 같은 프로세스 안에서 동일한 모델 경로와 실행 설정을 공유한다. 최초 요청에 로딩하고 추론을 직렬화한다. 여러 검색 모드를 한 번에 평가할 때도 같은 임베딩 모델을 사용한다. MCP 어댑터는 기존 API를 호출한다.

`vram_limit_mib`를 켠 프로세스끼리는 같은 임시 폴더의 CUDA 장치 번호별 OS 잠금을 사용한다. 잠금 파일이 남아도 프로세스 종료 시 소유권은 풀린다. 별도 CLI가 같은 GPU를 사용하려 하면 `cpu_fallback: true`에서 CPU로 전환하고, 꺼져 있으면 오류를 반환한다. 임시 경로 또는 GPU 번호 매핑이 다른 세션과 타사 프로세스에는 이 잠금이 적용되지 않는다.

6 GiB는 PyTorch 할당기의 상한이다. 전용 메모리를 미리 확보하지 않는다. 같은 프로세스의 다른 PyTorch 작업도 함께 제한되며 기존의 더 낮은 한도를 유지한다. CUDA 자체 사용량과 외부 Qwen, Windows, 디스플레이의 사용량은 별도다. 실제 여유는 모델 양자화, KV 캐시와 배치에 따라 달라진다.

CUDA 메모리 부족 시 실제 입력 배치 크기를 절반씩 줄여 같은 입력을 재시도한다. 한 건에서도 실패하거나 로딩 중 메모리가 부족하면 허용된 경우 CPU에서 다시 불러온다. CUDA를 사용할 수 없을 때도 마찬가지다. 축소된 배치와 CPU 전환은 해당 서비스가 살아 있는 동안 유지된다. 경로 오류와 손상된 모델은 그대로 실패한다.

```powershell
# 공통 실행기 기본 포트. 일반 API는 8765를 사용한다.
$api = "http://127.0.0.1:18765"
$r = Invoke-RestMethod "$api/v1/resources"
$r.embedding
$r.reranker
nvidia-smi
```

검색 전에는 `loaded=false`일 수 있다. 실제 문서 색인과 검색 후 `device`, `effective_limit_mib`, `batch_size`, `oom_count`, `fallback`을 확인한다. `free_mib`는 장치 전체 여유, `allocated_mib`, `reserved_mib`, `peak_reserved_mib`는 현재 프로세스의 PyTorch 수치다. 보호 모드에서는 이 경로를 공개하지 않는다. 관리형 평가 보고서는 모델을 사용한 모드의 `embedding`에 상태를 남긴다.

## 토큰 한도

직접 답변은 `/props`의 `default_generation_settings.n_ctx`와 설정 중 작은 값에서 출력과 여유를 뺀다. 슬롯이 32K라면 기본 입력 한도는 **27,648토큰**이다. 시스템 지시, 이전 대화, 질문, 검색 근거를 모두 포함한다. `/apply-template`와 `/tokenize`로 생성 직전에 확인한다. 초과 시 근거를 임의로 자르지 않고 `token_budget_exceeded`로 보류한다. 서버가 계측을 지원하지 않으면 `token_counter_unavailable`로 보류한다. `/v1/retrieve`와 기본 근거 검색은 Qwen이 내려가도 동작한다.

외부 Agent의 대화 기록은 EquipmentRAG가 알 수 없다. MCP `search_knowledge` 또는 `POST /v1/context`에 `used_tokens`를 전달한다. 이미 소비한 입력에는 시스템, 도구 정의, 이력, 질문과 외부 포장 형식을 포함하고 이번 `sources` 배열과 출력은 제외한다. 보호 모드에서는 `allow_answer`가 필요하다. 설정 한도 32,768에서 27,000을 이미 썼다면 아래 요청에는 648토큰까지 근거가 들어간다.

```json
{"query":"PreAlign 제품 이송 조건","source_type":"document","max_tokens":4000,"used_tokens":27000}
```

`stats.evidence_limit`는 남은 공간과 `max_tokens` 중 작은 값이다. `stats.model_tokens`는 출처를 포함한 압축 JSON 배열을 서버에서 센 결과다. 근거가 안 들어가면 `INSUFFICIENT_EVIDENCE`, 남은 공간이 없으면 HTTP 413, 계측 실패 시 503을 반환한다. `used_tokens`를 생략하면 기존 추정 방식으로 동작한다. 최종 메시지를 조립한 Agent가 도구 응답 전체의 길이를 다시 확인한다.

## 현장 검증 순서

1. Qwen만 구동하고 `/props`의 슬롯 한도와 `nvidia-smi` 사용량을 기록한다.
2. 자동 색인 중 문서·코드·통합 검색을 반복한다. GPU 모델이 중복 로딩되지 않고 메모리 사용량이 안정되는지 확인한다. `fallback`이 있으면 CPU 동작과 GPU 측정을 구분한다.
3. 실제 긴 한국어 문서, 소스 코드, 대화 이력을 포함한 질문으로 생성한다. API의 `usage`와 보류 사유, 피크 메모리, 응답 시간을 확인한다.
4. [Phase 7 평가](PHASE7_QUALITY.md)에서 `--answers --max-tokens 4000 --answer-tokens 4096`으로 근거 유지율과 답변 인용을 점검한다. GPU 평가 시 같은 GPU를 점유한 별도 EquipmentRAG 프로세스를 종료하고 시험 색인을 사용한다.

참고 문서 · [llama.cpp 서버 API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [PyTorch 메모리 할당 제한](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)
