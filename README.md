# OraclePrime

**A multi-task multimodal reasoning framework for oracle bone character interpretation**

OraclePrime takes an image of one oracle bone glyph and proposes a modern Chinese character, with an analysis of the glyph and its possible evolution. A ConvNeXt V2 classifier supplies the initial candidate to a Qwen2.5-VL-7B reasoning model trained with multi-task pretraining, supervised fine-tuning and GRPO. [Paper PDF](https://scis.scichina.com/cn/2026/SSI-2025-0551.pdf) [Paper Citation](https://www.sciengine.com/SSI/doi/10.1360/SSI-2025-0551)

## Model and data

| Artifact | Contents | Download |
| --- | --- | --- |
| OraclePrime-7B | Merged BF16 reasoning weights, processor and ConvNeXt classifier | [Hugging Face model](https://huggingface.co/van-jinp/OraclePrime-7B/tree/cf78dd198fafb960c318f2ebc5fbf0684e407149) |
| EVOBC training subset | 80,767 pretraining records and 72,014 unique images in a 188 MiB ZIP | [Hugging Face dataset](https://huggingface.co/datasets/van-jinp/OraclePrime-Training-Subset/tree/090f7b277706b8ea67787dbd4e977c11aedd8c2e) |

## Quick start

The reference environment uses Python 3.10, PyTorch 2.8.0 and one 24 GiB CUDA GPU with BF16 support for inference. The classifier runs on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . -r requirements.txt

hf download van-jinp/OraclePrime-7B --revision cf78dd198fafb960c318f2ebc5fbf0684e407149 \
  --local-dir weights/oracleprime-7b
python inference/predict.py --model-dir weights/oracleprime-7b --image /path/to/glyph.png
```

The command prints one JSON object. `candidate` is the classifier's top prediction, `prediction` is the first complete `<prediction>` field with surrounding whitespace removed, and `response` is the full generated text. An empty or missing prediction produces `null`. The release command uses greedy decoding and a 2,048-token output limit. Treat proposed readings as suggestions for expert review.

## Training data

```bash
hf download van-jinp/OraclePrime-Training-Subset EVOBC-training-subset.zip \
  --repo-type dataset --revision 090f7b277706b8ea67787dbd4e977c11aedd8c2e \
  --local-dir datasets
unzip datasets/EVOBC-training-subset.zip -d datasets/evobc-subset
```

The archive contains four pretraining indexes under `splits/train/`, shared images and a manifest. Bronze inscriptions, clerical script, seal script and Warring States script contribute 25,627, 3,568, 4,434 and 47,138 records respectively. Each index is a UTF-8 JSON array with Swift `messages` and a list of image paths relative to the dataset root. The manifest records the upstream index revision and per-split counts. [EVOBC source and license](https://github.com/RomanticGodVAN/character-Evolution-Dataset)

## Training

Install the training dependencies in the environment above.

```bash
python -m pip install -r requirements-train.txt
```

Run `python -m scripts.train STAGE --model MODEL --data-root DATA_ROOT --output-dir OUTPUT_DIR`. The default training device list is `0,1,2,3,4,5,6,7`. Use `--dataset` with a list of paths relative to `DATA_ROOT` to supply a custom set of indexes. `--dry-run` verifies the indexes and prints the Swift flags and row counts.

| Stage | Initialization | Training inputs |
| --- | --- | --- |
| `pt-perception` | Qwen2.5-VL-7B-Instruct | Modern-character and radical recognition |
| `pt-cross-script` | Merged perception checkpoint | Four ancient-script EVOBC splits and cross-period recognition |
| `pt-interpretation` | Merged cross-script checkpoint | Evolution text, pictographic descriptions and dictionary text |
| `sft` | Merged interpretation checkpoint | Single-glyph messages with assistant targets |
| `grpo` | Single-glyph SFT checkpoint | Single-glyph messages with a `solution` field for the rewards |

The EVOBC archive supplies the four ancient-script inputs for `pt-cross-script`. To run that stage with just the released subset, pass its indexes explicitly.

```bash
python -m scripts.train pt-cross-script --model weights/perception-merged \
  --data-root datasets/evobc-subset --output-dir outputs/cross-script \
  --dataset splits/train/ancient_bi_recognition_pretrain_train.json \
            splits/train/ancient_cs_recognition_pretrain_train.json \
            splits/train/ancient_ss2_recognition_pretrain_train.json \
            splits/train/ancient_wsc_recognition_pretrain_train.json
```

For the full training recipe, assemble the additional inputs listed above from sources you can use. Use the same `messages` and relative `images` schema for each stage. For text-only records, set `images` to an empty list. SFT asks the model to refine a candidate in the user message and provides an assistant target. GRPO uses the candidate in the user message and a reference response in `solution`. For the glyph sources and task construction, see the paper, EVOBC, HUST-OBC and OBIMD. [Paper PDF](https://scis.scichina.com/cn/2026/SSI-2025-0551.pdf) · [EVOBC](https://huggingface.co/datasets/HaisuGuan/EVOBC) · [HUST-OBC](https://github.com/Pengjie-W/HUST-OBC) · [OBIMD](https://huggingface.co/datasets/KLOBIP/OBIMD)

Use the custom tuner when merging a pretraining checkpoint and the LoRA tuner when merging a GRPO checkpoint. Pass the same base that the adapter was trained against.

```bash
python -m scripts.train merge --tuner custom --model weights/base \
  --adapter outputs/pt/checkpoint-400 --output-dir weights/pt-merged
```

Rerun the preceding stages to rebuild intermediate weights. The historical cross-script step-400 merged checkpoint is currently unavailable. The configurations preserve the original stage-specific length settings. Training logs use the console.

To train the classifier, arrange the full EVOBC corpus under `EVOBC_ROOT/train` and `EVOBC_ROOT/val` with the six-digit class IDs as folder names. The classifier configuration uses the full 13,714-class inventory. [EVOBC download and character metadata](https://github.com/RomanticGodVAN/character-Evolution-Dataset)

```bash
torchrun --nproc-per-node=8 -m scripts.train_classifier --launcher pytorch \
  --data-root datasets/EVOBC --output-dir outputs/classifier
```

To export a classifier checkpoint you trained, pass the published EVOBC character lookup and the checkpoint from MMPreTrain. `--trust-checkpoint` permits deserializing the saved training metadata. Use it for your own checkpoint.

```bash
python -m scripts.export_classifier --checkpoint /path/to/epoch.pth \
  --lookup /path/to/evobc-key.json --output-dir weights/oracleprime-7b/classifier \
  --trust-checkpoint
```

## Evaluation

For an independent evaluation, supply UTF-8 JSON Lines with `id` and `prediction` in the reference file and `id` and `response` in the output file.

```bash
python -m scripts.score --references references.jsonl --predictions predictions.jsonl
```

The scorer uses the first complete prediction tag and preserves the reference cohort as the denominator. It counts missing or malformed predictions as incorrect.

## Citation

```bibtex
@article{wan2026oracleprime,
  title = {A multi-task multimodal reasoning framework for oracle bone character interpretation},
  author = {Wan, Jinpeng and Liu, Yuliang and Bai, Xiang},
  journal = {Scientia Sinica Informationis},
  year = {2026},
  volume = {56},
  number = {9},
  pages = {2342--2357},
  doi = {10.1360/SSI-2025-0551},
  url = {https://scis.scichina.com/cn/2026/SSI-2025-0551.pdf}
}
```

Code is available under [Apache-2.0](LICENSE). The data archive carries CC BY-NC-SA 4.0. [Third-party notices](NOTICE.md)
