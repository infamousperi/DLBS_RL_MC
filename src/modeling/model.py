import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50, fcn_resnet50, lraspp_mobilenet_v3_large

from . import config as C

ARCHS = ("fcn_resnet50", "deeplabv3_resnet50", "lraspp_mobilenet", "unet_resnet34")
ARCH_LABELS = {
    "fcn_resnet50": "FCN-ResNet50",
    "deeplabv3_resnet50": "DeepLabV3-ResNet50",
    "lraspp_mobilenet": "LR-ASPP-MobileNetV3",
    "unet_resnet34": "U-Net-ResNet34",
}
ARCHS_WITH_AUX_HEAD = ("fcn_resnet50", "deeplabv3_resnet50")


class OutputAsDict(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return {"out": self.net(x)}


def _build_unet(cfg):
    import segmentation_models_pytorch as smp

    return OutputAsDict(smp.Unet(encoder_name="resnet34", encoder_weights="imagenet" if cfg.pretrained else None,
                                 classes=cfg.num_classes))


def _add_dropout_before_classifier(model, cfg):
    if cfg.arch == "lraspp_mobilenet":
        head = model.classifier
        head.low_classifier = nn.Sequential(nn.Dropout2d(cfg.dropout), head.low_classifier)
        head.high_classifier = nn.Sequential(nn.Dropout2d(cfg.dropout), head.high_classifier)
    elif cfg.arch == "unet_resnet34":
        model.net.segmentation_head = nn.Sequential(nn.Dropout2d(cfg.dropout), *model.net.segmentation_head)


def build_model(cfg):
    resnet = ResNet50_Weights.IMAGENET1K_V2 if cfg.pretrained else None
    if cfg.arch == "fcn_resnet50":
        model = fcn_resnet50(weights=None, weights_backbone=resnet, num_classes=cfg.num_classes, aux_loss=cfg.aux_loss)
    elif cfg.arch == "deeplabv3_resnet50":
        model = deeplabv3_resnet50(weights=None, weights_backbone=resnet, num_classes=cfg.num_classes,
                                   aux_loss=cfg.aux_loss)
    elif cfg.arch == "lraspp_mobilenet":
        mobilenet = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if cfg.pretrained else None
        model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=mobilenet, num_classes=cfg.num_classes)
    elif cfg.arch == "unet_resnet34":
        model = _build_unet(cfg)
    else:
        raise ValueError(f"unknown architecture: {cfg.arch}")
    _add_dropout_before_classifier(model, cfg)
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.p = cfg.dropout
    return model.to(C.DEVICE)


def uses_aux_head(cfg):
    return cfg.aux_loss and cfg.arch in ARCHS_WITH_AUX_HEAD


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
