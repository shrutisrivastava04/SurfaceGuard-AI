import torch
import torch.nn as nn
import torch.nn.functional as F


class SegFormerB3MultiLabel(nn.Module):
    def __init__(self, num_classes=4, scale=2.0):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        self.scale = scale
        cfg = SegformerConfig.from_pretrained("nvidia/segformer-b3-finetuned-ade-512-512", num_labels=num_classes)
        self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        h, w = x.shape[-2:]
        big = F.interpolate(x, size=(int(h * self.scale), int(w * self.scale)), mode="bilinear", align_corners=False)
        logits = self.net(pixel_values=big).logits
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


class ConvBNReLU(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.conv1 = ConvBNReLU(i + skip, o)
        self.conv2 = ConvBNReLU(o, o)

    def forward(self, x, skip=None):
        if skip is None:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        else:
            x = torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="nearest"), skip], 1)
        return self.conv2(self.conv1(x))


class EfficientNetB2UNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        import timm
        self.encoder = timm.create_model("efficientnet_b2", pretrained=False, features_only=True, out_indices=(0, 1, 2, 3, 4))
        ch = self.encoder.feature_info.channels()
        self.up4 = UpBlock(ch[4], ch[3], 256)
        self.up3 = UpBlock(256, ch[2], 128)
        self.up2 = UpBlock(128, ch[1], 64)
        self.up1 = UpBlock(64, ch[0], 32)
        self.up0 = UpBlock(32, 0, 16)
        self.dropout = nn.Dropout2d(0.1)
        self.head = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        f0, f1, f2, f3, f4 = self.encoder(x)
        d = self.up1(self.up2(self.up3(self.up4(f4, f3), f2), f1), f0)
        out = self.head(self.dropout(self.up0(d)))
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


class DoubleConv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(ConvBNReLU(i, o), ConvBNReLU(o, o))


class ScratchUNet(nn.Module):
    def __init__(self, num_classes=4, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.pool = nn.MaxPool2d(2)
        self.enc1, self.enc2 = DoubleConv(3, c[0]), DoubleConv(c[0], c[1])
        self.enc3, self.enc4 = DoubleConv(c[1], c[2]), DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.bottleneck_dropout = nn.Dropout2d(0.2)
        for n in (4, 3, 2, 1):
            setattr(self, f"up{n}", nn.ConvTranspose2d(c[n], c[n - 1], 2, stride=2))
            setattr(self, f"dec{n}", DoubleConv(c[n - 1] * 2, c[n - 1]))
        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d = self.bottleneck_dropout(self.bottleneck(self.pool(e4)))
        for n, e in zip((4, 3, 2, 1), (e4, e3, e2, e1)):
            d = getattr(self, f"dec{n}")(torch.cat([getattr(self, f"up{n}")(d), e], 1))
        return self.head(d)
