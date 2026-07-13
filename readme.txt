多光谱分割项目

模型选择：Tiny U-Net

使用现成库：import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=4,
    classes=3,
    activation=None,
)