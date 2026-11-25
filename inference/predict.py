import argparse
import json
import os
from pathlib import Path

from oracleprime.classifier import load_classifier
from oracleprime.prompts import parse_prediction, reasoning_messages


def predict(image, model_dir):
    os.environ.setdefault('MAX_PIXELS', '1003520')
    import torch
    from swift.llm import InferRequest, PtEngine, RequestConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('OraclePrime inference requires a CUDA device with bfloat16 support.')

    classifier = load_classifier(model_dir / 'classifier')
    candidate = classifier(str(image))[0]['pred_class']
    del classifier

    engine = PtEngine(
        str(model_dir), torch_dtype=torch.bfloat16, model_type='qwen2_5_vl',
        attn_impl='sdpa', device_map={'': 0},
    )
    request = InferRequest(messages=reasoning_messages(candidate), images=[str(image)])
    result = engine.infer([request], RequestConfig(max_tokens=2048, temperature=0), use_tqdm=False)
    response = result[0].choices[0].message.content
    return {'candidate': candidate, 'prediction': parse_prediction(response), 'response': response}


def main():
    parser = argparse.ArgumentParser(description='Interpret a single oracle bone glyph.')
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f'image does not exist: {args.image}')
    if not (args.model_dir / 'model.safetensors.index.json').is_file():
        parser.error(f'model bundle is incomplete: {args.model_dir}')
    try:
        result = predict(args.image.resolve(), args.model_dir.resolve())
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
