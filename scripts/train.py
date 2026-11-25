import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from oracleprime.prompts import SYSTEM_PROMPT


REPO = Path(__file__).resolve().parents[1]
TUNER = REPO / 'scripts' / 'tuner.py'
REWARDS = REPO / 'scripts' / 'rewards.py'


def local_file(root, relative):
    candidate = Path(relative)
    full = (root / candidate).resolve()
    if candidate.is_absolute() or '..' in candidate.parts or not full.is_relative_to(root):
        raise ValueError(f'expected a relative path within the data root: {relative!r}')
    if not full.is_file():
        raise FileNotFoundError(f'dataset file is missing: {relative}')
    return full


def prepare_dataset(root, relative, target, stage):
    source = local_file(root, relative)
    rows = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'{relative}: expected a nonempty JSON array')
    for index, row in enumerate(rows, start=1):
        prefix = f'{relative}: row {index}'
        messages = row.get('messages') if isinstance(row, dict) else None
        if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant')
            or not isinstance(m.get('content'), str) for m in messages
        ):
            raise ValueError(f'{prefix}: expected Swift messages with string content')
        if stage == 'sft' and messages[-1]['role'] != 'assistant':
            raise ValueError(f'{prefix}: SFT expects an assistant target')
        if stage == 'grpo' and (not isinstance(row.get('solution'), str) or not row['solution'].strip()):
            raise ValueError(f'{prefix}: GRPO expects a nonempty solution')
        images = row.get('images', [])
        if not isinstance(images, list) or any(not isinstance(i, str) or not i for i in images):
            raise ValueError(f'{prefix}: expected a list of relative image paths')
        row['images'] = [str(local_file(root, image)) for image in images]
    if target is not None:
        with target.open('w', encoding='utf-8') as handle:
            json.dump(rows, handle, ensure_ascii=False)
    return len(rows)


def flags(options):
    command = []
    for key, value in options.items():
        values = value if isinstance(value, list) else [value]
        command.append(f'--{key}')
        command.extend(str(v).lower() if isinstance(v, bool) else str(v) for v in values)
    return command


def stage_command(args, config, scratch):
    spec = config['stages'][args.stage]
    inputs = args.dataset if args.dataset else spec['datasets']
    if len(set(inputs)) != len(inputs):
        raise ValueError('duplicate training dataset')
    root = args.data_root.resolve()
    paths = []
    counts = {}
    for index, name in enumerate(inputs):
        target = scratch / f'{index:02d}.json'
        counts[name] = prepare_dataset(root, name, None if args.dry_run else target, args.stage)
        paths.append(name if args.dry_run else str(target))

    options = dict(config['common'])
    if args.stage != 'grpo':
        options.update(config['sft_common'])
    options.update(spec['args'])
    options.update(model=args.model, output_dir=args.output_dir.resolve(), dataset=paths)
    if args.stage.startswith('pt-'):
        options['external_plugins'] = TUNER
    if args.stage in ('sft', 'grpo'):
        options['system'] = SYSTEM_PROMPT
    if args.stage == 'grpo':
        options['external_plugins'] = REWARDS
    if args.max_steps is not None:
        options['max_steps'] = args.max_steps
    return ['swift', 'rlhf' if args.stage == 'grpo' else 'sft', *flags(options)], counts


def merge_command(args):
    output = args.output_dir.resolve()
    if output.exists():
        raise ValueError('merge output directory already exists')
    adapter = args.adapter.resolve()
    if not (adapter / 'adapter_model.safetensors').is_file():
        raise FileNotFoundError('adapter_model.safetensors is missing')
    options = {
        'model': args.model, 'use_hf': True, 'adapters': adapter,
        'output_dir': output, 'merge_lora': True, 'train_type': args.tuner, 'load_args': False,
    }
    if args.tuner == 'custom':
        if not (adapter / 'vit.safetensors').is_file():
            raise FileNotFoundError('custom tuner merge requires vit.safetensors')
        options['external_plugins'] = TUNER
    return ['swift', 'export', *flags(options)]


def main():
    config = json.loads((REPO / 'configs' / 'train.json').read_text(encoding='utf-8'))
    parser = argparse.ArgumentParser(description='Launch an OraclePrime training stage or merge an adapter.')
    parser.add_argument('stage', choices=[*config['stages'], 'merge'])
    parser.add_argument('--model', required=True, help='Base model ID or local checkpoint')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--dataset', nargs='+', help='Override the default indexes with paths relative to data-root')
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--tuner', choices=('custom', 'lora'))
    args = parser.parse_args()
    if args.stage == 'merge':
        if args.adapter is None or args.tuner is None:
            parser.error('merge requires --adapter and --tuner')
        run_env = {'CUDA_VISIBLE_DEVICES': args.gpus, 'MAX_PIXELS': '1003520'}
    else:
        if args.data_root is None:
            parser.error('training requires --data-root')
        if args.max_steps is not None and args.max_steps < 1:
            parser.error('--max-steps must be positive')
        devices = args.gpus.split(',')
        if any(not device.isdigit() for device in devices) or len(set(devices)) != len(devices):
            parser.error('--gpus must list distinct numeric CUDA device indices')
        run_env = {
            'CUDA_VISIBLE_DEVICES': args.gpus, 'NPROC_PER_NODE': str(len(devices)),
            'MAX_PIXELS': '1003520',
        }
    try:
        with tempfile.TemporaryDirectory(prefix='oracleprime-index-') as scratch:
            if args.stage == 'merge':
                command, counts = merge_command(args), {}
            else:
                command, counts = stage_command(args, config, Path(scratch))
            if args.dry_run:
                print(json.dumps({'command': command, 'rows': counts, 'environment': run_env}, ensure_ascii=False))
            else:
                subprocess.run(command, env={**os.environ, **run_env}, check=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode, f'Swift exited with status {exc.returncode}\n')


if __name__ == '__main__':
    main()
