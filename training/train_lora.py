"""Opt-in local LoRA training; adapter weights are not bundled or automatically deployed."""
import argparse, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODELS=('Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-7B-Instruct')
def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,default=MODELS[0]);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,choices=[1,2,3],default=1);p.add_argument('--max-length',type=int,choices=[512,1024],default=512);args=p.parse_args()
    if args.output.exists(): raise SystemExit('Output exists. Choose a new version directory.')
    import torch
    if not torch.cuda.is_available(): raise SystemExit('A supported CUDA GPU is required for this script. No training started.')
    from transformers import AutoTokenizer,AutoModelForCausalLM,Trainer,TrainingArguments
    from peft import LoraConfig,get_peft_model
    tokenizer=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=dtype,trust_remote_code=False)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    model.config.use_cache=False
    model.print_trainable_parameters()
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    def encode(row):
        msgs=row['messages']; prefix=tokenizer.apply_chat_template(msgs[:-1],tokenize=True,add_generation_prompt=True); full=tokenizer.apply_chat_template(msgs,tokenize=True,add_generation_prompt=False)
        if full[:len(prefix)]!=prefix: raise ValueError('Unexpected chat template: assistant boundary mismatch')
        if len(full)>args.max_length or len(full)<=len(prefix): raise ValueError('Example exceeds length limit or lacks completion')
        return {'input_ids':full,'attention_mask':[1]*len(full),'labels':[-100]*len(prefix)+full[len(prefix):]}
    rows=[encode(row) for row in read_rows(ROOT/'train.jsonl')]
    def collate(batch):
        length=max(len(x['input_ids']) for x in batch)
        pad={'input_ids':tokenizer.pad_token_id,'attention_mask':0,'labels':-100}
        return {k:torch.tensor([x[k]+[v]*(length-len(x[k])) for x in batch],dtype=torch.long) for k,v in pad.items()}
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    config=TrainingArguments(output_dir=str(out),num_train_epochs=args.epochs,per_device_train_batch_size=1,gradient_accumulation_steps=8,learning_rate=5e-5,logging_steps=5,save_strategy='epoch',save_total_limit=1,report_to=[],bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,seed=20261204,remove_unused_columns=False,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    trainer=Trainer(model=model,args=config,train_dataset=rows,data_collator=collate)
    trainer.train();model.save_pretrained(out/'adapter');tokenizer.save_pretrained(out/'adapter')
    (out/'run.json').write_text(json.dumps({'base_model':args.model,'examples':len(rows),'epochs':args.epochs,'status':'training finished; independent evaluation required'},indent=2),encoding='utf-8')
if __name__=='__main__': main()
