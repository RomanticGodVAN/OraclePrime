import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]


def cli(module, *args):
    return subprocess.run(
        [sys.executable, '-m', module, *map(str, args)],
        cwd=REPO, capture_output=True, text=True, check=False,
    )


class StageTests(unittest.TestCase):
    def test_grpo_validates_local_sample_and_records_reward_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'glyph.png').touch()
            sample = {'images': ['glyph.png'], 'messages': [{'role': 'user', 'content': '<image>'}],
                      'solution': '<prediction>人</prediction>'}
            (root / 'sample.json').write_text(json.dumps([sample]), encoding='utf-8')
            result = cli('scripts.train', 'grpo', '--model', 'test/model', '--data-root', root,
                         '--output-dir', root / 'out', '--dataset', 'sample.json', '--dry-run')
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['rows'], {'sample.json': 1})
            self.assertEqual(report['command'][:2], ['swift', 'rlhf'])
            self.assertIn('mmobc_result', report['command'])
            self.assertFalse((root / 'out').exists())

    def test_prepared_index_preserves_multiple_images_and_solution(self):
        from scripts.train import prepare_dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('b.png', 'a.png'):
                (root / name).touch()
            record = {
                'id': 'example', 'images': ['b.png', 'a.png'],
                'messages': [{'role': 'user', 'content': '<image><image>'}],
                'solution': '<prediction>人</prediction>',
            }
            (root / 'source.json').write_text(json.dumps([record]), encoding='utf-8')
            target = root / 'prepared.json'
            self.assertEqual(prepare_dataset(root, 'source.json', target, 'grpo'), 1)
            self.assertEqual(json.loads(target.read_text()), [{
                **record, 'images': [str(root / name) for name in record['images']],
            }])

    def test_dataset_paths_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            (parent / 'outside.png').touch()
            root = parent / 'dataset'
            root.mkdir()
            (root / 'sample.json').write_text(json.dumps([{
                'images': ['../outside.png'], 'messages': [{'role': 'assistant', 'content': '人'}],
            }]), encoding='utf-8')
            result = cli('scripts.train', 'pt-perception', '--model', 'test/model', '--data-root', root,
                         '--output-dir', parent / 'out', '--dataset', 'sample.json', '--dry-run')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('relative path within the data root', result.stderr)


class ScoreTests(unittest.TestCase):
    def test_exact_match_keeps_missing_and_incomplete_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            refs = [{'id': str(i), 'prediction': '人'} for i in range(4)]
            preds = [{'id': '0', 'response': '<prediction> 人 </prediction>'},
                     {'id': '1', 'response': '<prediction>人立</prediction>'},
                     {'id': '2', 'response': '<prediction>人'}]
            for name, records in [('refs', refs), ('preds', preds)]:
                (root / name).write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
            result = cli('scripts.score', '--references', root / 'refs', '--predictions', root / 'preds')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {
                'correct': 1, 'total': 4, 'missing_or_invalid': 2, 'class_accuracy': 0.25,
            })
