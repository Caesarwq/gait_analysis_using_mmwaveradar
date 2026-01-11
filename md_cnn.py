import torch
import torch.nn as nn
from torchvision import models


class MicroDopplerCNN(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=True, dropout=0.5):
        super().__init__()

        resnet = None
        if pretrained:
            # Pretrained indirilemezse otomatik fallback
            try:
                resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            except Exception as e:
                print(f"[WARN] Pretrained indirilemedi / kullanilamadi -> pretrained=False. ({e})")
                resnet = models.resnet18(weights=None)
        else:
            resnet = models.resnet18(weights=None)

        # 1ch input
        old_conv = resnet.conv1
        resnet.conv1 = nn.Conv2d(
            1, 64,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )

        # pretrained ise 3->1 collapse
        if pretrained:
            try:
                with torch.no_grad():
                    w_old = old_conv.weight.data  # (64,3,k,k)
                    w_new = w_old.mean(dim=1, keepdim=True)
                    resnet.conv1.weight.copy_(w_new)
            except Exception:
                pass

        # head
        in_features = resnet.fc.in_features
        resnet.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        self.backbone = resnet

        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)
