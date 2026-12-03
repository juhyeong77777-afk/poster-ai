# Poster AI V5 — 독서 기반 지속 학습

V3의 검색(RAG)과 달리 실제 책 문장의 다음 토큰을 예측하는 목표로 LoRA 어댑터를 학습한다. 기본 모델은 V4와 동일한 Qwen2.5 텍스트 Instruct 1.5B 또는 7B이며 기존 Ollama/WebLLM 운영 모델과 별개이다. GPU 훈련 및 결과 적용은 아직 수행하지 않았다.

1. 학습에 사용할 권리를 확보한 공개 도메인 또는 허용 라이선스 도서(UTF-8 TXT/MD)를 로컬 `book_corpus/`에 넣는다. 공개 도메인 여부는 이용 지역 및 번역본에 따라 다르므로 확인한다. 개인정보, 비밀키, 무단 복제 도서는 제외한다. 최소 3권의 서로 다른 도서 필요. 자동 다운로드하지 않는다.
2. V4와 동일한 PyTorch CUDA 환경 및 `training/requirements.txt`를 설치한다.
3. `python -m unittest discover -s training -p 'test_books.py' -v`
4. `python training/train_books.py --books book_corpus --output training_runs/v5-books-001 --rights-confirmed`
5. `book_training.json`으로 학습 토큰 수 및 분리된 도서에 대한 학습 전후 손실을 비교한다. 동일한 책에서 잘라낸 조각을 양쪽에 넣지 않는다. 유사 판본/번역은 수동 검사 필요.
6. 별도의 글쓰기, 독해, 지시 이해, 사실성, 안전성 평가를 시행한다. 기존 능력의 퇴행을 막기 위해 균형 있는 자료 및 후속 지도학습이 필요할 수 있다. 손실이 낮아져도 범용 지능 향상을 뜻하지 않는다. 평가를 통과하기 전 기존 서비스에 적용하지 않는다.

도서 원문과 어댑터는 Git에 커밋하지 않는다. 검색 시스템은 그대로 유지되며, 실제 학습은 로컬에서 명시적으로 실행할 때만 시작한다. 모델 다운로드 및 라이선스 확인 필요. 7B는 GPU 메모리가 충분해야 하며, 이 스크립트는 QLoRA가 아니다. 책의 내용이나 문체가 자동으로 정확하게 기억되는 것은 아니다.

참고: https://aclanthology.org/2020.acl-main.740/ ; https://huggingface.co/docs/transformers/en/tasks/language_modeling
