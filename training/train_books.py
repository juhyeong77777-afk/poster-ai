"""Continued next-token training on actual book text, using local LoRA adapters."""
import argparse
import json
import math
from pathlib import Path
from book_corpus import read_books, split_books, token_blocks

MODELS = ('Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-3B-Instruct', 'Qwen/Qwen2.5-Coder-3B-Instruct')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--books', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--eval-books', type=Path, help='Separate fixed evaluation corpus')
    p.add_argument('--prior-adapter', type=Path, help='Continue training an adapter for the same base model')
    p.add_argument('--model', choices=MODELS, default=MODELS[0])
    p.add_argument('--length', type=int, choices=(256, 512, 1024), default=512)
    p.add_argument('--epochs', type=int, choices=(1, 2, 3), default=1)
    p.add_argument('--rights-confirmed', action='store_true', help='Only corpus you have rights to use for training.')
    p.add_argument('--4bit',dest='quantized',action='store_true')
    a = p.parse_args()
    if not a.rights_confirmed:
        p.error('Confirm training rights for every book with --rights-confirmed.')
    if a.output.exists():
        p.error('Choose a new output directory; existing runs are preserved.')
    if a.eval_books:
        train_docs, eval_docs = read_books(a.books), read_books(a.eval_books)
        if not train_docs or not eval_docs or {d for d,_ in train_docs} & {d for d,_ in eval_docs}:
            p.error('Training and evaluation books must be nonempty and disjoint.')
    else:
        train_docs, eval_docs = split_books(read_books(a.books))
    if a.prior_adapter:
        config = json.loads((a.prior_adapter / 'adapter_config.json').read_text(encoding='utf-8'))
        if config.get('base_model_name_or_path') != a.model:
            p.error('Prior adapter base model differs from requested model.')
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU unavailable; no weights were trained.')
    from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, set_seed
    from peft import get_peft_model, LoraConfig
    set_seed(20261204)
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train = token_blocks(train_docs, tok, a.length)
    valid = token_blocks(eval_docs, tok, a.length)
    if len(train) < 8 or not valid:
        raise SystemExit('Corpus is too small for this experiment. Add more books.')
    from low_vram import load_trainable
    model, dtype = load_trainable(a.model,a.quantized,a.prior_adapter)
    model.print_trainable_parameters()
    def collate(batch):
        n = max(len(x['input_ids']) for x in batch)
        pads = {'input_ids': tok.pad_token_id, 'attention_mask': 0, 'labels': -100}
        return {k: torch.tensor([x[k] + [v] * (n - len(x[k])) for x in batch], dtype=torch.long) for k, v in pads.items()}
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    args = TrainingArguments(output_dir=str(out), num_train_epochs=a.epochs, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=8, learning_rate=2e-5,
        logging_steps=10, save_strategy='epoch', save_total_limit=1, report_to=[],
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16, seed=20261204,
        remove_unused_columns=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False})
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=valid, data_collator=collate)
    if a.prior_adapter:
        before = trainer.evaluate()['eval_loss']
    else:
        with model.disable_adapter():
            before = trainer.evaluate()['eval_loss']
    trainer.train()
    after = trainer.evaluate()['eval_loss']
    if not all(math.isfinite(x) for x in (before, after)):
        raise RuntimeError('Non-finite evaluation loss; do not deploy.')
    model.save_pretrained(out / 'adapter')
    tok.save_pretrained(out / 'adapter')
    report = {'base_model': a.model, 'training_books': len(train_docs), 'heldout_books': len(eval_docs),
        'train_tokens_per_epoch': sum(len(x['input_ids']) for x in train), 'epochs': a.epochs,
        'baseline_eval_loss': before, 'trained_eval_loss': after,
        'status': 'experimental adapter; instruction following, safety and writing evaluation required before use'}
    (out / 'book_training.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
