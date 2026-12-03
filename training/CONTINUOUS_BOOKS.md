# V7 — 새 책을 계속 학습하는 로컬 실험

- 실제 학습은 사용자의 CUDA PC에서 실행한다. ChatGPT/GitHub가 GPU를 제공하지 않는다.
- 학습 권리가 확인된 책만 `book_corpus/approved/` 아래 science, math, computing, philosophy, society, language, design, fiction 폴더에 UTF-8 TXT/MD로 넣는다. 별도의 고정 평가 도서는 `book_corpus/heldout/`에 넣는다. 자동 웹 수집은 제공하지 않는다. 소설 목표 5%, 비문학 95%는 선택 가능한 책 수 기준의 가중 목표이지 정확한 토큰 비율이 아니다.
- GPU 호환 PyTorch, transformers, peft, accelerate, bitsandbytes 설치 후 프로젝트 루트에서 실행:

```
python training/continuous_books.py --books book_corpus/approved --eval-books book_corpus/heldout --output training_runs/v7-continuous --rights-confirmed --hours 24
```

기본 모델은 Qwen2.5 1.5B Instruct, QLoRA, 256토큰이다. RTX 2060 실제 검증 필요. 새 책이 없으면 5분마다 확인하고 기다린다. 실행 시간은 최대 24시간을 목표로 제한하고 미완료 책은 완료로 기록하지 않는다. 중단/다시 실행하면 이전에 승인된 어댑터와 읽은 책 기록을 이어받는다. 중간 배치 체크포인트 복구는 지원하지 않으므로 미완료 책은 처음부터 다시 학습한다. STOP 파일을 출력 폴더에 만들면 현재 책 종료 후 정지한다. 강제 종료 뒤 lock 폴더가 남으면 다른 프로세스가 없음을 확인한 뒤 제거한다. 동일 출력 폴더는 동시 사용 금지.

책별 평가 손실이 이전 대비 5% 넘게 증가하면 해당 후보를 적용하지 않고 이전 어댑터 유지. 이 임계값은 실험적 기준이며 일반 추론·글쓰기·안전성 평가는 아니다. 후보가 통과해도 운영 모델에 자동 배포하지 않는다. 원문과 모델은 로컬에만 보관한다. 학습 기록은 실제 GPU 실행 뒤에만 생성된다. GPU 오류 또는 학습 실패 시 실행을 멈춘다. 저장공간 사용량은 정기적으로 점검한다. 유사 판본 및 번역의 중복은 별도 검토가 필요하다.
