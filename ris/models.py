"""Models: DR grade classifier and lesion-segmentation U-Net."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

NUM_GRADES = 5


def _backbone(name: str, pretrained: bool):
    if name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    elif name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    else:
        raise ValueError(name)
    return net, dim


class GradeClassifier(nn.Module):
    """head='ce'      -> 5 logits, one per grade (standard multi-class).
    head='ordinal' -> 4 logits; logit k models P(grade > k). The predicted grade is the
                      number of thresholds passed, so the model is built around the fact
                      that grades are ordered."""

    def __init__(self, backbone: str = "efficientnet_b0", head: str = "ordinal", pretrained: bool = True):
        super().__init__()
        self.head_type = head
        self.backbone, dim = _backbone(backbone, pretrained)
        out = NUM_GRADES if head == "ce" else NUM_GRADES - 1
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, out))

    def forward(self, x):
        return self.head(self.backbone(x))

    @torch.no_grad()
    def predict_grade(self, logits: torch.Tensor) -> torch.Tensor:
        if self.head_type == "ce":
            return logits.argmax(1)
        return (torch.sigmoid(logits) > 0.5).sum(1)

    @torch.no_grad()
    def grade_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Probability of each grade (for analysis)."""
        if self.head_type == "ce":
            return logits.softmax(1)
        p_gt = torch.sigmoid(logits)                                    # P(y > k), k = 0..3
        p_gt = torch.cummin(p_gt, dim=1).values                         # enforce monotonic
        ones, zeros = torch.ones_like(p_gt[:, :1]), torch.zeros_like(p_gt[:, :1])
        cdf = torch.cat([ones, p_gt, zeros], 1)
        return (cdf[:, :-1] - cdf[:, 1:]).clamp_min(0)


def ordinal_targets(y: torch.Tensor) -> torch.Tensor:
    k = torch.arange(NUM_GRADES - 1, device=y.device)
    return (y[:, None] > k[None, :]).float()


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class UNetResNet34(nn.Module):
    """U-Net whose encoder is an ImageNet-pretrained ResNet-34.

    Encoder features at 1/2, 1/4, 1/8, 1/16, 1/32 resolution are passed to the decoder
    through skip connections, which restore the fine spatial detail needed for lesions
    that are only a few pixels wide. Output: one logit map per lesion type (multi-label,
    so overlapping lesion types are allowed)."""

    def __init__(self, n_classes: int = 4, pretrained: bool = True):
        super().__init__()
        r = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)          # 64,  1/2
        self.pool = r.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4  # 64,128,256,512
        self.up4 = _Up(512, 256, 256)
        self.up3 = _Up(256, 128, 128)
        self.up2 = _Up(128, 64, 64)
        self.up1 = _Up(64, 64, 32)
        self.up0 = _Up(32, 0, 16)
        self.out = nn.Conv2d(16, n_classes, 1)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.enc1(self.pool(s0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.up4(e4, e3)
        d = self.up3(d, e2)
        d = self.up2(d, e1)
        d = self.up1(d, s0)
        d = self.up0(d)
        return self.out(d)


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
