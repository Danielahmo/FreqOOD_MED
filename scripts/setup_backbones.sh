#!/bin/bash
# Clone the official DINOv2 / DINOv3 repositories and download the ViT-B weights.
set -e
mkdir -p third_party weights

[ -d third_party/dinov2 ] || git clone https://github.com/facebookresearch/dinov2.git third_party/dinov2
[ -d third_party/dinov3 ] || git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3

# DINOv2 ViT-B/14 (public download)
[ -f weights/dinov2_vitb14_pretrain.pth ] || \
    wget -P weights https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth

# DINOv3 ViT-B/16 (gated): request access in the DINOv3 repository, then place the file in weights/
if [ ! -f weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth ]; then
    echo "DINOv3 weights not found. Request access via the DINOv3 repository and save"
    echo "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth in weights/"
fi
