'''Classification head for the 37-breed Oxford-IIIT Pet task.

Dropout rationale:
    CustomDropout is applied after each of the two hidden fully-connected
    layers (4096-dim).  These layers hold ~120 M of the model's ~134 M
    parameters and are highly prone to memorisation.  Placing dropout here
    (and NOT in the convolutional encoder) follows the original VGG paper's
    practice and allows the encoder's spatial feature hierarchy to remain
    deterministic, which benefits the downstream localization and
    segmentation heads that share the same backbone.
'''

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class VGG11Classifier(nn.Module):
    '''VGG-11 backbone -> adaptive-pool -> 3-layer FC classifier.'''

    def __init__(
        self,
        num_classes: int = 37,
        in_channels: int = 3,
        dropout_p: float = 0.5,
    ):
        super().__init__()
        self.encoder = VGG11Encoder(in_channels=in_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        fc_input_dim = 512 * 7 * 7
        self.classifier = nn.Sequential(
            nn.Linear(fc_input_dim, 4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, num_classes),
        )

        # FC weight setup
        for layer in self.classifier:
            if hasattr(layer, 'weight') and layer.weight.dim() > 1:
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            if hasattr(layer, 'bias') and layer.bias is not None:
                layer.bias.data.zero_()

        # init FC head for stable training
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x: '[B, C, H, W]' input images.
        Returns:
            '[B, num_classes]' raw logits (no softmax).
        '''
        feat = self.encoder(x)
        feat = self.avgpool(feat)
        feat = feat.view(feat.size(0), -1)
        return self.classifier(feat)
