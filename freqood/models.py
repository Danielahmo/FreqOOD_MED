"""Contrastive fine-tuning model (DINOv2 / DINOv3 ViT-B) and the OpenOOD evaluation wrapper."""
import torch
import torch.nn as nn
import torch.nn.functional as F

HUB_NAMES = {'dinov2': 'dinov2_vitb14', 'dinov3': 'dinov3_vitb16'}


def load_backbone(backbone, repo_dir, weights=None):
    """Load a ViT-B backbone from a local clone of the official DINOv2/DINOv3 repository."""
    encoder = torch.hub.load(repo_dir, HUB_NAMES[backbone], source='local', pretrained=False)
    if weights is not None:
        encoder.load_state_dict(torch.load(weights, map_location='cpu'))
    return encoder


class ContrastiveModel(nn.Module):
    """Backbone with the last `n_trainable_blocks` blocks and the final norm trainable, plus a projection head.

    forward(x) returns (CLS features after the final norm, L2-normalized projection).
    """

    def __init__(self, encoder, backbone, embed_dim=768, proj_dim=128, n_trainable_blocks=2):
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone

        for p in self.encoder.parameters():
            p.requires_grad = False
        self.n_frozen = len(self.encoder.blocks) - n_trainable_blocks
        for blk in self.encoder.blocks[self.n_frozen:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in self.encoder.norm.parameters():
            p.requires_grad = True

        if backbone == 'dinov2':
            self.projection_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, proj_dim),
            )
        else:
            self.projection_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.BatchNorm1d(embed_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.1),
                nn.Linear(embed_dim, proj_dim),
            )

    def _features_dinov2(self, x):
        x = self.encoder.prepare_tokens_with_masks(x)
        with torch.no_grad():
            for blk in self.encoder.blocks[:self.n_frozen]:
                x = blk(x)
        for blk in self.encoder.blocks[self.n_frozen:]:
            x = blk(x)
        return self.encoder.norm(x)[:, 0]

    def _features_dinov3(self, x):
        enc = self.encoder
        x, hw = enc.prepare_tokens_with_masks(x, None)
        x_list, rope = [x], [hw]

        def rope_sincos():  # recomputed per block, as in the DINOv3 forward
            if enc.rope_embed is None:
                return [None for _ in rope]
            return [enc.rope_embed(H=H, W=W) for H, W in rope]

        with torch.no_grad():
            for blk in enc.blocks[:self.n_frozen]:
                x_list = blk(x_list, rope_sincos())
        x_list = [t.detach() for t in x_list]
        for blk in enc.blocks[self.n_frozen:]:
            x_list = blk(x_list, rope_sincos())
        return enc.norm(x_list[0])[:, 0]

    def forward(self, x):
        feats = self._features_dinov2(x) if self.backbone == 'dinov2' else self._features_dinov3(x)
        proj = F.normalize(self.projection_head(feats), dim=1)
        return feats, proj


def load_finetuned(backbone, repo_dir, checkpoint, device='cpu'):
    """Rebuild a fine-tuned ContrastiveModel from a saved state dict."""
    model = ContrastiveModel(load_backbone(backbone, repo_dir), backbone)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()


class OODNet(nn.Module):
    """Encoder + linear classifier with the interface expected by OpenOOD/OpenMIBOOD postprocessors."""

    def __init__(self, encoder, classifier):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier

    def forward(self, x, return_feature=False, return_feature_list=False):
        feats = self.encoder(x)  # CLS token after the final norm
        logits = self.classifier(feats)
        if return_feature:
            return logits, feats
        if return_feature_list:
            return logits, [feats]
        return logits

    def get_fc(self):
        fc = self.classifier
        return fc.weight.cpu().detach().numpy(), fc.bias.cpu().detach().numpy()
