# Poster AI V4 — 학습 실험 환경

이 디렉터리는 기존 V3 웹사이트와 별개인 **학습 준비 단계**다. 실제 모델 가중치는 아직 학습하지 않았으며 현재 운영 모델은 변경하지 않는다. 텍스트 Qwen2.5 1.5B/7B Instruct를 대상으로 한 LoRA 실험이며 기존 Qwen3-VL/Ollama 및 WebLLM에 자동 연결되지 않는다. 파인튜닝에는 호환 CUDA GPU, 충분한 메모리/디스크, 모델 다운로드 및 이용 조건 검토가 필요하다. 학습 코드의 실제 GPU 실행은 미검증이다.

## 시작
1. Python 3.10 이상 가상환경 및 GPU에 맞는 PyTorch를 설치한다: https://pytorch.org/get-started/locally/
2. `python -m pip install -r training/requirements.txt`
3. `python training/build_data.py`
4. `python -m unittest discover -s training -p 'test_data.py' -v`
5. `python training/train_lora.py --output training_runs/v4-001` (명시적 로컬 실행, 기본 1.5B, 1 epoch)
6. `python training/evaluate.py --adapter training_runs/v4-001/adapter --output training_runs/v4-001/evaluation.json`

## 자료 및 평가
- 원본 작성 예제와 결정적 수식 생성만 사용한다. 개인 대화, 비밀키, 상용 도서 원문은 넣지 않았다. 실제 책은 이용 권한이 있는 자료만 별도의 RAG 저장소에 등록한다.
- 데이터는 소규모 시작점이다. 수학 예제가 과대표집되어 범용 지능을 대표하지 않는다. 사실 정확성, 한국어 표현, 코드 검증, 자료 기반 답변, 불확실성 및 개인정보 보호 예제를 점차 선별·확장해야 한다.
- 학습/홀드아웃 질문은 중복되지 않도록 검사한다. 다만 수식 유형은 유사하므로 일반화 능력을 충분히 측정하지 못한다. 별도 비공개·다양한 외부 평가와 안전성 검토가 추가로 필요하다. 공개 홀드아웃은 반복 튜닝용으로 쓰지 않는다.
- 학습 손실은 지능 점수가 아니다. 동일한 테스트에서 모델 전후 성능을 비교하고, 기능 퇴행과 안전성 악화가 없는지 확인하기 전 운영에 적용하지 않는다.
- GPU 실험 및 학습 결과는 자동 실행하지 않는다. 로컬 학습 결과 디렉터리와 모델 파일은 Git에 올리지 않는다.

## 참고 공개 연구
- Constitutional AI (Anthropic, 2022): https://arxiv.org/abs/2212.08073
- LIMA (2023): https://arxiv.org/abs/2305.11206
- QLoRA (2023): https://arxiv.org/abs/2305.14314
- PEFT: https://huggingface.co/docs/peft/index

현재 구현은 지도학습 기반 LoRA이며 RLAIF/DPO/QLoRA, 새로운 사전 학습, 대규모 지식 학습은 미구현이다. Claude 초기 모델과 동등하다는 실험 근거는 없다.
