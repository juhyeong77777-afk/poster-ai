"""Local opt-in queue: train on new rights-cleared books, retain versioned adapters."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from book_corpus import read_books

WEIGHTS = {'science':25,'math':20,'computing':20,'philosophy':10,
           'society':10,'language':5,'design':5,'fiction':5}


def choose(candidates, counts):
    """Weighted selection by number of completed/attempted books, not tokens."""
    if not candidates:
        return None
    return min(candidates, key=lambda x: ((counts.get(x[0],0)+1)/WEIGHTS[x[0]], x[0], str(x[1])))


def candidates(root, excluded):
    found = []
    for category in WEIGHTS:
        for path in sorted((root/category).rglob('*')):
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in {'.txt','.md'}:
                continue
            if any(p.is_symlink() for p in path.parents if p != root.parent):
                continue
            try:
                rows = read_books(path)
            except (OSError, UnicodeError, ValueError) as exc:
                print(f'Ignoring {path.name}: {exc}', flush=True)
                continue
            if rows and rows[0][0] not in excluded:
                digest, _ = rows[0]
                found.append((category,path,digest))
    return found


def write_state(path, state):
    temp = path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(state,f,ensure_ascii=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--books',type=Path,required=True)
    p.add_argument('--eval-books',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=('Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-3B-Instruct','Qwen/Qwen2.5-7B-Instruct'),default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--length',type=int,choices=(256,512,1024),default=256)
    p.add_argument('--hours',type=float,default=24)
    p.add_argument('--poll-seconds',type=int,default=300)
    p.add_argument('--rights-confirmed',action='store_true')
    p.add_argument('--exit-when-empty',action='store_true',help='Exit when all approved books have been attempted (cloud cost control).')
    a=p.parse_args()
    if not a.rights_confirmed: p.error('Confirm rights for every training and evaluation book.')
    if not 0 < a.hours <= 24 or not 15 <= a.poll_seconds <= 3600: p.error('Hours must be 0–24 and poll seconds 15–3600.')
    root, fixed, out = a.books.resolve(), a.eval_books.resolve(), a.output.resolve()
    if not root.is_dir() or not fixed.is_dir() or root==fixed or root in fixed.parents or fixed in root.parents or out==root or root in out.parents or out==fixed or fixed in out.parents:
        p.error('Use existing, separate corpus folders and an external output folder.')
    held = {d for d,_ in read_books(fixed)}
    if not held: p.error('Provide separate evaluation books.')
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'continuous.lock'
    try: lock.mkdir()
    except FileExistsError: p.error('Another run may be active. Check before removing a stale lock.')
    try:
        statefile=out/'state.json'
        config={'model':a.model,'length':a.length,'eval_hashes':sorted(held),'quantized':True}
        state=json.loads(statefile.read_text(encoding='utf-8')) if statefile.exists() else {'config':config,'records':{},'latest':None}
        if state['config'] != config: p.error('Configuration/evaluation corpus changed. Choose a new output folder.')
        write_state(statefile,state)
        import torch
        if not torch.cuda.is_available(): raise SystemExit('CUDA GPU unavailable; no training started.')
        deadline=time.monotonic()+a.hours*3600
        while time.monotonic()<deadline:
            if (out/'STOP').exists(): break
            if {d for d,_ in read_books(fixed)} != held: raise SystemExit('Evaluation corpus changed. Stopping.')
            counts={c:0 for c in WEIGHTS}
            for rec in state['records'].values(): counts[rec['category']]+=1
            item=choose(candidates(root,held|set(state['records'])),counts)
            if item is None:
                if a.exit_when_empty:
                    print('No new approved books. Exiting.',flush=True)
                    break
                print('No new approved books. Waiting.',flush=True)
                time.sleep(min(a.poll_seconds,max(0,deadline-time.monotonic())))
                continue
            category,path,digest=item
            # Snapshot the exact text selected; don't train from a live file that may change.
            rows=read_books(path)
            if not rows or rows[0][0]!=digest: continue
            job=out/('book-'+uuid.uuid4().hex)
            job.mkdir()
            snapshot=job/'book.txt'
            snapshot.write_text(rows[0][1],encoding='utf-8')
            run=job/'run'
            cmd=[sys.executable,str(Path(__file__).with_name('train_books.py')),'--books',str(snapshot),'--eval-books',str(fixed),'--output',str(run),'--model',a.model,'--length',str(a.length),'--4bit','--rights-confirmed']
            if state['latest']: cmd += ['--prior-adapter',str(out/state['latest']/'adapter')]
            print('Training new book:',category,path.name,flush=True)
            try:
                subprocess.run(cmd,check=True,timeout=max(1,deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                print('Time limit reached; unfinished book not counted.',flush=True);break
            except subprocess.CalledProcessError:
                print('Training failed; no completion recorded. Check logs/GPU before restart.',flush=True);return 1
            finally:
                snapshot.unlink(missing_ok=True)
            report=json.loads((run/'book_training.json').read_text(encoding='utf-8'))
            before,after=report['baseline_eval_loss'],report['trained_eval_loss']
            accepted=math.isfinite(before) and math.isfinite(after) and after<=before*1.05 and {d for d,_ in read_books(fixed)}==held
            if accepted: state['latest']=str(run.relative_to(out))
            state['records'][digest]={'category':category,'title':path.name,'accepted':accepted,'tokens':report['train_tokens_per_epoch'],'run':str(run.relative_to(out))}
            write_state(statefile,state)
            print('Candidate saved; accepted by book-loss gate:',accepted,flush=True)
            if not accepted: print('Candidate rejected; prior adapter retained.',flush=True)
    finally:
        lock.rmdir()

if __name__=='__main__': raise SystemExit(main())
