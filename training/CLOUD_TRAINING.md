# Poster AI V8 — 클라우드 GPU 학습 실행 환경

GPU 서버에서 V7 독서 학습을 실행하고 영구 저장 공간에 결과를 보관한다. 사용자 PC는 학습 서버가 아니다. V8은 GPU를 임대하거나 결제하거나 클라우드 계정을 연결하지 않는다. 실제 GPU 학습 미검증. 클라우드 서비스의 이용 자격, 비용 및 보호자 동의가 필요한 경우 이를 먼저 확인한다.

## 서버 준비

- 이용 조건을 충족하는 GPU 환경에서 NVIDIA CUDA와 호환되는 PyTorch를 설치한다. Python 3.10–3.12 권장. 4비트 학습에 필요한 `transformers`, `peft`, `accelerate`, `bitsandbytes`를 설치한다. `python -m pip install -r training/requirements.txt 'bitsandbytes>=0.43.3,<1'`.
- 공식 설치 안내: https://pytorch.org/get-started/locally/ ; https://huggingface.co/docs/transformers/en/quantization/bitsandbytes
- 서버에 프로젝트를 내려받고, 영구 저장소를 연결한다. 예시 `/workspace/poster-data`는 실제 영구 볼륨 경로로 교체한다. 임시 디스크나 클라우드 작업 종료 시 삭제되는 파일 시스템을 쓰면 기록이 사라질 수 있다. 클라우드 서비스가 GPU에서 실제 실행 중이어야 PC를 꺼도 학습이 이어진다.

## 실행 순서 (프로젝트 루트)

```sh
python training/cloud_job.py --workspace /workspace/poster-data init
python training/cloud_job.py --workspace /workspace/poster-data status
python training/cloud_job.py --workspace /workspace/poster-data run --dry-run
```

`approved/science`, `math`, `computing`, `philosophy`, `society`, `language`, `design`, `fiction`에 이용 권리를 확인한 UTF-8 TXT/MD 원문을 추가한다. 별도 `heldout` 폴더에 독립 평가 도서를 넣는다. 자동 수집 없음. 민감한 자료는 올리지 않는다. 소설 5% 목표는 V7의 책 수 기준 선택 가중치이며 실제 비율 보장 없음.

```sh
python training/cloud_job.py --workspace /workspace/poster-data run --rights-confirmed --hours 1
```

기본 모델은 Qwen2.5 1.5B Instruct, QLoRA, 256토큰이다. 기존 가중치를 이어받는 경우 동일한 모델·길이·평가 도서를 유지한다. 다른 모델로 바꿀 때는 새 작업 공간을 만든다. 시작 전에 CUDA, 의존성, 저장 공간, 신규 책 여부를 검사한다. 새 책이 없으면 즉시 종료한다. 기본 1시간, 최대 24시간이며 학습 프로세스에 적용되는 시간 제한이지 공급자의 청구 한도가 아니다. 시간 초과 시 미완료 책은 다음 세션에 처음부터 재시작한다. STOP 파일을 만들면 현재 책을 끝낸 뒤 정지한다. 이후 재개하려면 실행 중인 프로세스가 없는지 확인하고 STOP을 제거한다. 강제 종료 후 남은 lock 역시 다른 실행이 없을 때만 제거한다.

`status`는 실제 완료 기록과 대기 도서 수를 표시한다. lock 존재는 실행 중임을 증명하지 않는다. 상태와 모델 어댑터는 영구 볼륨에 남는다. 클라우드 작업을 다시 실행할 때 동일한 볼륨을 연결한다. 실제 GPU 서버 종료와 과금 중단은 클라우드 제공자 콘솔에서 직접 확인해야 한다. 무료 노트북은 세션 종료 및 GPU 할당 한도가 있으므로 24시간 실행을 보장하지 않는다. 제한 회피용 자동 접속/유지 기능은 제공하지 않는다.

## 결과 가져오기

```sh
python training/cloud_job.py --workspace /workspace/poster-data status
python training/cloud_job.py --workspace /workspace/poster-data export --destination /workspace/poster-v8-adapter.zip
```

평가 손실 기준을 통과한 최근 후보 어댑터와 훈련 보고서만 내보낸다. 일반 지능·글쓰기·코딩·안전성 향상은 별도 평가 필요. 운영 모델에 자동 적용하지 않는다. 현재 Ollama의 Qwen3-VL과 학습에 사용한 Qwen2.5 텍스트 모델은 서로 다른 기반 모델이므로 이 어댑터를 그대로 Qwen3-VL에 연결할 수 없다. 동일한 기반 모델로 내보내기/병합 및 양자화·실행 검증을 별도로 수행해야 한다.

테스트: `python -m unittest discover -s training -p 'test_*.py' -v`.
