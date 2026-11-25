import argparse
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def export(checkpoint, lookup, output, *, trust_checkpoint):
    import torch
    from mmengine.config import Config
    from safetensors.torch import save_file

    # The training EMA hook put its inference tensors in state_dict when saving.
    snapshot = torch.load(checkpoint, map_location='cpu', weights_only=not trust_checkpoint)
    config = Config.fromfile(str(REPO / 'configs' / 'convnextv2_large.py'))
    class_ids = list(snapshot['meta']['dataset_meta']['classes'])
    if class_ids != list(config.class_ids):
        raise ValueError('Checkpoint class ordering does not match the EVOBC classifier configuration.')
    character_map = json.loads(lookup.read_text(encoding='utf-8'))
    labels = {
        'class_ids': class_ids,
        'characters': [character_map[identifier.removeprefix('0')] for identifier in class_ids],
    }
    inference_config = {
        'default_scope': config.default_scope,
        'model': config.model,
        'data_preprocessor': config.data_preprocessor,
        'test_dataloader': {'dataset': {'type': 'CustomDataset', 'pipeline': config.test_pipeline}},
    }
    output.mkdir(parents=True, exist_ok=False)
    save_file(snapshot['state_dict'], str(output / 'model.safetensors'), metadata={'format': 'pt'})
    (output / 'config.json').write_text(json.dumps(inference_config, indent=2) + '\n', encoding='utf-8')
    (output / 'labels.json').write_text(json.dumps(labels, ensure_ascii=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Export a trusted local MMPreTrain checkpoint for OraclePrime.')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted local .pth checkpoint')
    parser.add_argument('--lookup', type=Path, required=True, help='EVOBC Key&Value.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--trust-checkpoint', action='store_true',
        help='Allow pickle metadata from a checkpoint you created or independently trust',
    )
    args = parser.parse_args()
    export(args.checkpoint, args.lookup, args.output_dir, trust_checkpoint=args.trust_checkpoint)


if __name__ == '__main__':
    main()
