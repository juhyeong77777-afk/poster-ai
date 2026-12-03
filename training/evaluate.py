"""Compare unmodified model and LoRA adapter on the same held-out exact-answer tests."""
import argparse,json,re,unicodedata
from pathlib import Path
from train_lora import MODELS,read_rows
ROOT=Path(__file__).resolve().parent
def normalize(x):return unicodedata.normalize('NFKC',x).strip().strip('`').strip().rstrip('.').strip()
def score(expected,actual):return normalize(expected)==normalize(actual)
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,default=MODELS[0]);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise SystemExit('Choose a new report path.')
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel,PeftConfig
    if not torch.cuda.is_available():raise SystemExit('CUDA GPU not available; no evaluation performed.')
    cfg=PeftConfig.from_pretrained(str(a.adapter));
    if cfg.base_model_name_or_path!=a.model:raise SystemExit('Adapter base model mismatch.')
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=False)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=dtype,trust_remote_code=False).to('cuda').eval()
    cases=read_rows(ROOT/'holdout.jsonl'); results=[]
    def run(m,row):
        ids=tok.apply_chat_template(row['messages'][:-1],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda')
        with torch.inference_mode(): output=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=64,do_sample=False,pad_token_id=tok.eos_token_id)
        return tok.decode(output[0,ids.shape[-1]:],skip_special_tokens=True)
    for row in cases:
        expected=row['messages'][-1]['content'];actual=run(model,row)
        results.append({'category':row['category'],'question':row['messages'][-2]['content'],'expected':expected,'baseline':actual,'baseline_correct':score(expected,actual)})
    tuned=PeftModel.from_pretrained(model,str(a.adapter)).eval()
    for row,result in zip(cases,results):
        result['tuned']=run(tuned,row);result['tuned_correct']=score(result['expected'],result['tuned'])
    report={'model':a.model,'n':len(results),'baseline_correct':sum(r['baseline_correct'] for r in results),'tuned_correct':sum(r['tuned_correct'] for r in results),'limitations':'Small exact-answer smoke benchmark, not a broad intelligence or safety certification. Do not tune against this holdout.','cases':results}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print({k:v for k,v in report.items() if k!='cases'})
if __name__=='__main__':main()
