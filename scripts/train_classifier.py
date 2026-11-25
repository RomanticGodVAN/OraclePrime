import argparse
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='Train the OraclePrime ConvNeXt V2 classifier.')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--launcher', choices=('none', 'pytorch'), default='none')
    args = parser.parse_args()

    from mmengine.config import Config
    from mmengine.runner import Runner

    config = Config.fromfile(str(REPO / 'configs' / 'convnextv2_large.py'))
    root = args.data_root.resolve()
    expected = set(config.class_ids)
    for split in ('train', 'val'):
        directory = root / split
        if not directory.is_dir():
            parser.error(f'missing EVOBC split directory: {directory}')
        actual = {item.name for item in directory.iterdir() if item.is_dir()}
        if actual != expected:
            parser.error(
                f'{directory}: expected all EVOBC class folders '
                f'({len(expected - actual)} missing, {len(actual - expected)} unexpected)'
            )
    for dataloader in (config.train_dataloader, config.val_dataloader, config.test_dataloader):
        dataloader.dataset.data_root = str(root)
    config.work_dir = str(args.output_dir.resolve())
    config.launcher = args.launcher
    Runner.from_cfg(config).train()


if __name__ == '__main__':
    main()
