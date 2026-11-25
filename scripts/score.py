import argparse
import json
from pathlib import Path

from oracleprime.prompts import parse_prediction


def read_jsonl(path):
    records = {}
    with path.open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = record.get('id') if isinstance(record, dict) else None
            if not isinstance(key, str) or not key:
                raise ValueError(f'{path}:{number}: expected a nonempty string id')
            if key in records:
                raise ValueError(f'{path}:{number}: duplicate id {key!r}')
            records[key] = record
    return records


def score(references, predictions):
    unknown = predictions.keys() - references.keys()
    if unknown:
        raise ValueError(f'predictions contain an unknown id: {min(unknown)!r}')
    if not references:
        raise ValueError('reference cohort is empty')
    correct = missing_or_invalid = 0
    for key, record in references.items():
        label = record.get('prediction')
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f'empty reference prediction for id {key!r}')
        prediction = parse_prediction(predictions.get(key, {}).get('response'))
        missing_or_invalid += prediction is None
        correct += prediction == label.strip()
    total = len(references)
    return {
        'correct': correct, 'total': total, 'missing_or_invalid': missing_or_invalid,
        'class_accuracy': correct / total,
    }


def main():
    parser = argparse.ArgumentParser(description='Score first <prediction> tags against a fixed reference cohort.')
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = score(read_jsonl(args.references), read_jsonl(args.predictions))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
