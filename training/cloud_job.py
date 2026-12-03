"""Provider-neutral cloud GPU entry point. No billing, provisioning or remote access."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from book_corpus import read_books
from continuous_books import WEIGHTS, candidates

MODELS = ('Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-3B-Instruct',
          'Qwen/Qwen2.5-7B-Instruct')


def paths(workspace):
    if not workspace.is_absolute():
        raise ValueError('Specify an absolute path on a persistent cloud volume.')
    workspace = workspace.resolve()
    if workspace == Path(workspace.anchor):
        raise ValueError('Use a dedicated workspace, not the volume root.')
    return workspace / 'approved', workspace / 'heldout', workspace / 'runs'


def init(workspace):
    approved, heldout, runs = paths(workspace)
    for path in [heldout, runs, *(approved / c for c in WEIGHTS)]:
        path.mkdir(parents=True, exist_ok=True)
    print('Workspace ready:', workspace, flush=True)
    print('Add licensed books to approved/<category> and distinct evaluation books to heldout.')


def read_state(runs):
    statefile = runs / 'state.json'
    return json.loads(statefile.read_text(encoding='utf-8')) if statefile.exists() else {'records': {}, 'latest': None}


def status(workspace):
    approved, heldout, runs = paths(workspace)
    state = read_state(runs)
    held = {d for d, _ in read_books(heldout)}
    pending = {x[2] for x in candidates(approved, held | set(state['records']))}
    records = list(state['records'].values())
    return {'attempted_books': len(records), 'accepted_books': sum(bool(r['accepted']) for r in records),
            'rejected_books': sum(not r['accepted'] for r in records), 'pending_books': len(pending),
            'evaluation_books': len(held), 'accepted_tokens': sum(r['tokens'] for r in records if r['accepted']),
            'latest_candidate': state['latest'], 'lock_present_not_proof_of_running': (runs / 'continuous.lock').exists(),
            'stop_requested': (runs / 'STOP').exists()}


def command(workspace, model, hours, length):
    approved, heldout, runs = paths(workspace)
    if not math.isfinite(hours) or not 0 < hours <= 24:
        raise ValueError('Hours must be greater than 0 and at most 24.')
    return [sys.executable, str(Path(__file__).with_name('continuous_books.py')), '--books', str(approved),
            '--eval-books', str(heldout), '--output', str(runs), '--model', model,
            '--length', str(length), '--hours', str(hours), '--rights-confirmed', '--exit-when-empty']


def preflight(workspace, model, length):
    approved, heldout, runs = paths(workspace)
    if not all(p.is_dir() for p in (approved, heldout, runs)):
        raise ValueError('Initialize the workspace first.')
    if any(p.is_symlink() for p in (approved, heldout, runs)):
        raise ValueError('Workspace subdirectories must not be symlinks.')
    if (runs / 'continuous.lock').exists():
        raise ValueError('A lock exists. Confirm the previous job is stopped before removing a stale lock.')
    if (runs / 'STOP').exists():
        raise ValueError('STOP is present. Remove it deliberately before resuming.')
    state = read_state(runs)
    held = {d for d, _ in read_books(heldout)}
    if not held:
        raise ValueError('At least one separate evaluation book is required.')
    expected = {'model': model, 'length': length, 'eval_hashes': sorted(held), 'quantized': True}
    if 'config' in state and state['config'] != expected:
        raise ValueError('Existing run uses different model, length or evaluation corpus; use a new workspace.')
    if not candidates(approved, held | set(state['records'])):
        print('No pending approved books. No GPU training started.', flush=True)
        return False
    if shutil.disk_usage(runs).free < 5 * 1024**3:
        raise ValueError('Less than 5 GiB free on the workspace. Free space before starting; larger models may need much more.')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. No training started.')
    import bitsandbytes, transformers, peft, accelerate  # noqa: F401 - verify dependencies
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Training uses paid GPU time if your provider charges. This program does not control provider billing.', flush=True)
    return True


def export(workspace, destination):
    _, _, runs = paths(workspace)
    state = read_state(runs)
    latest = state.get('latest')
    if not latest:
        raise ValueError('No accepted adapter to export yet.')
    run = (runs / latest).resolve()
    if runs.resolve() not in run.parents:
        raise ValueError('Invalid adapter location in state.')
    adapter = run / 'adapter'
    report = run / 'book_training.json'
    if adapter.is_symlink() or not adapter.is_dir() or not (adapter / 'adapter_model.safetensors').is_file() or not report.is_file():
        raise ValueError('Accepted adapter files are incomplete.')
    # Export trained weights and their configuration only; never book text or state/history.
    allowed = {'adapter_model.safetensors', 'adapter_config.json', 'tokenizer.json', 'tokenizer_config.json',
               'special_tokens_map.json', 'vocab.json', 'merges.txt', 'added_tokens.json', 'chat_template.jinja'}
    files = [p for p in adapter.iterdir() if p.name in allowed]
    if any(p.is_symlink() or not p.is_file() for p in files + [report]):
        raise ValueError('Unexpected symlink or file type in export.')
    if not any(p.name == 'adapter_config.json' for p in files):
        raise ValueError('Adapter configuration missing.')
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, 'adapter/' + p.name)
        z.write(report, 'book_training.json')
    print('Exported experimental adapter:', destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, required=True)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('init')
    sub.add_parser('status')
    run = sub.add_parser('run')
    run.add_argument('--model', choices=MODELS, default=MODELS[0])
    run.add_argument('--hours', type=float, default=1)
    run.add_argument('--length', type=int, choices=(256, 512, 1024), default=256)
    run.add_argument('--rights-confirmed', action='store_true')
    run.add_argument('--dry-run', action='store_true')
    ex = sub.add_parser('export')
    ex.add_argument('--destination', type=Path, required=True)
    a = p.parse_args()
    try:
        if a.action == 'init': init(a.workspace)
        elif a.action == 'status': print(json.dumps(status(a.workspace), ensure_ascii=False, indent=2))
        elif a.action == 'export': export(a.workspace, a.destination)
        elif a.action == 'run':
            cmd = command(a.workspace, a.model, a.hours, a.length)
            if a.dry_run:
                print(json.dumps({'dry_run': True, 'command': cmd, 'training_started': False}, indent=2))
                return 0
            if not a.rights_confirmed:
                raise ValueError('Confirm rights for all training and evaluation books first.')
            if preflight(a.workspace, a.model, a.length):
                return subprocess.run(cmd, check=False).returncode
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        print('Cloud job error:', e, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
