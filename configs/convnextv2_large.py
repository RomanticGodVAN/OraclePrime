# Based on the ConvNeXt V2 and training configuration from MMPreTrain.
import os


default_scope = 'mmpretrain'
num_classes = 13714
class_ids = tuple(f'{index:06d}' for index in range(1, num_classes + 1))
data_root = os.environ.get('EVOBC_ROOT', 'datasets/EVOBC')

model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='ConvNeXt', arch='large', drop_path_rate=0.1,
        layer_scale_init_value=0.0, use_grn=True,
    ),
    head=dict(
        type='LinearClsHead', in_channels=1536, num_classes=num_classes,
        init_cfg=None, loss=dict(type='LabelSmoothLoss', label_smooth_val=0.1),
    ),
    init_cfg=dict(
        type='TruncNormal', layer=['Conv2d', 'Linear'], std=0.02, bias=0.0,
    ),
)
data_preprocessor = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
    num_classes=num_classes,
)
load_image = dict(type='LoadImageFromFile', imdecode_backend='pillow')
pad = dict(type='Pad', size=(128, 128), pad_val=dict(img=255))
pack = dict(type='PackInputs')
test_pipeline = [
    load_image,
    dict(type='Resize', scale=128, keep_ratio=True, backend='pillow', interpolation='bilinear'),
    pad,
    pack,
]
train_pipeline = [
    load_image,
    dict(type='RandomResize', scale=(128, 128), ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=128),
    pad,
    dict(type='RandomFlip', direction='horizontal', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    pack,
]


def make_loader(split, pipeline):
    return dict(
        batch_size=108,
        num_workers=4,
        persistent_workers=True,
        pin_memory=True,
        collate_fn=dict(type='default_collate'),
        sampler=dict(type='DefaultSampler', shuffle=split == 'train'),
        dataset=dict(
            type='CustomDataset', data_root=data_root, data_prefix=split,
            metainfo=dict(classes=class_ids), pipeline=pipeline,
            extensions=('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif'),
        ),
    )


train_dataloader = make_loader('train', train_pipeline)
val_dataloader = test_dataloader = make_loader('val', test_pipeline)
train_cfg = dict(by_epoch=True, max_epochs=300, val_interval=1)
val_cfg = dict()
test_cfg = dict()
val_evaluator = test_evaluator = dict(type='Accuracy', topk=(1, 5))
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05),
    paramwise_cfg=dict(
        bias_decay_mult=0.0, norm_decay_mult=0.0, flat_decay_mult=0.0,
        custom_keys={'.absolute_pos_embed': dict(decay_mult=0.0),
                     '.relative_position_bias_table': dict(decay_mult=0.0)},
    ),
)
param_scheduler = [
    dict(type='LinearLR', by_epoch=True, end=20, start_factor=0.001, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', by_epoch=True, begin=20, eta_min=1e-5),
]
auto_scale_lr = dict(base_batch_size=1024)
custom_hooks = [dict(type='EMAHook', priority='ABOVE_NORMAL', momentum=0.0001)]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2, save_best='accuracy/top1'),
    logger=dict(type='LoggerHook', interval=100),
)
env_cfg = dict(
    cudnn_benchmark=False, mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
