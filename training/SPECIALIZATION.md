# V6 Poster specialist research and training

Priority: books first, then instruction recovery/reasoning, code/design, and visual tasks. This is a proposed curriculum, not evidence that a model was trained. Keep adapters and their base model identifiers separate; never load a text adapter onto a different model or a vision model.

## Book learning (not RAG)
Use rights-cleared UTF-8 TXT/MD books, including Korean literature, philosophy, science, history, and English literature. The existing `train_books.py` trains next-token LoRA on full books and holds out entire books. Review rights in your jurisdiction; a site's US public-domain status alone is not enough. Project Gutenberg https://www.gutenberg.org/policy/license and Wikisource https://ko.wikisource.org/ are candidate sources. Do not scrape or upload private/copyrighted documents without permission. No books are included or downloaded here. Start with a small pilot and increase only if held-out loss, writing and reasoning improve; don't mistake lower loss for better general intelligence.

## RTX 2060 (6 GB) experiment
Install a GPU-compatible PyTorch build, then training/requirements.txt and a compatible bitsandbytes release. The optional `--4bit` flag uses NF4 QLoRA; compatibility and memory use on your PC are not verified. Start at 1.5B and 256 tokens for book training, batch size 1. Do not expose the localhost server publicly.

From the training directory:
```
python train_books.py --books ../book_corpus --output ../training_runs/books_v6 --model Qwen/Qwen2.5-1.5B-Instruct --length 256 --4bit --rights-confirmed
python build_specialists.py
python train_lora.py --data specialist_train.jsonl --output ../training_runs/code_v6 --model Qwen/Qwen2.5-Coder-3B-Instruct --4bit
python build_vision.py --output ../training_runs/visual_fixtures
```
Each train invocation creates a separate experimental adapter from its specified base. Book and instruction adapters are not automatically merged or chained. The code/design examples are a smoke corpus, not a production training set. For better coding, add rights-cleared project-level source, code completion, bug-fix pairs and execute only trusted test code in an isolated environment. For visual understanding, generated shape and color fixtures are a small starting point; follow the official Qwen VL training format and trainer for real multimodal training: https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune . Install Pillow for fixture generation. The official trainer is not bundled or tested. Image generation is a separate task from image recognition; no image generation model is included.

## Evaluation
Reserve different books and project families for final evaluation, and separately score reasoning accuracy, working code, mobile layouts/accessibility, visual recognition, video temporal ordering, and editing output. Review safety and general instruction following before deployment. Actual GPU training, production benchmark and adapter export/import into Ollama remain unverified.

## Runtime
Use POSTER_CODE_MODEL to select an installed Ollama coder model for code/design modes. The original image mode uses the poster vision model. Video editing supports fixed commands (e.g. `편집 세로 무음 1.5배 0:10~0:25`) using FFmpeg. No automatic execution of generated shell or app code. The static browser-only site is unchanged.
