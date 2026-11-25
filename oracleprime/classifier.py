import json


def load_classifier(directory, device='cpu'):
    from mmengine.config import Config
    from mmpretrain import ImageClassificationInferencer
    from safetensors.torch import load_file

    config = Config(json.loads((directory / 'config.json').read_text(encoding='utf-8')))
    labels = json.loads((directory / 'labels.json').read_text(encoding='utf-8'))
    class_ids = labels['class_ids']
    characters = labels['characters']
    num_classes = config.model.head.num_classes
    if (len(class_ids) != num_classes or len(set(class_ids)) != num_classes
            or len(characters) != num_classes or any(not isinstance(c, str) or not c for c in characters)):
        raise ValueError('Classifier label table does not match the classifier head.')

    inferencer = ImageClassificationInferencer(
        config, pretrained=False, device=device, classes=characters,
    )
    inferencer.model.load_state_dict(load_file(str(directory / 'model.safetensors')), strict=True)
    return inferencer
