import sys
import torch
from types import SimpleNamespace

sys.path.insert(0, "src")

from input_utils.yaml_utils import load_yaml
from train_utils.model_selection import init_backbone_model
from models.FOCALModules import FOCAL


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

config_path = r"src\data\MOD.yaml"
dataset_config = load_yaml(config_path)

args = SimpleNamespace()

args.dataset = "MOD"
args.model = "DINOv3"
args.learn_framework = "FOCAL"
args.train_mode = "contrastive"
args.stage = "pretrain"
args.task = "vehicle_classification"
args.dataset_config = dataset_config
args.device = device


print("=" * 70)
print("TEST FOCAL + DINOV3 BACKWARD")
print("=" * 70)


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------
backbone = init_backbone_model(args)

model = FOCAL(
    args,
    backbone
).to(device)

model.train()


# ---------------------------------------------------------
# Fake input
# ---------------------------------------------------------
batch_size = 1

x1 = {
    "shake": {
        "audio": torch.randn(
            batch_size,
            2,
            10,
            1600,
            device=device
        ),

        "seismic": torch.randn(
            batch_size,
            2,
            10,
            20,
            device=device
        )
    }
}


x2 = {
    "shake": {
        "audio": torch.randn(
            batch_size,
            2,
            10,
            1600,
            device=device
        ),

        "seismic": torch.randn(
            batch_size,
            2,
            10,
            20,
            device=device
        )
    }
}


# ---------------------------------------------------------
# Forward
# ---------------------------------------------------------
features1, features2 = model(
    x1,
    x2,
    proj_head=True
)


# ---------------------------------------------------------
# Dummy differentiable loss
#
# Chưa dùng FOCAL loss thật.
# Mục tiêu chỉ kiểm tra gradient có chạy xuyên pipeline.
# ---------------------------------------------------------
loss = 0.0

for mod in features1:

    loss = loss + (
        features1[mod] - features2[mod]
    ).pow(2).mean()


print("Dummy loss:", loss.item())


# ---------------------------------------------------------
# Backward
# ---------------------------------------------------------
optimizer = torch.optim.AdamW(
    [
        p
        for p in model.parameters()
        if p.requires_grad
    ],
    lr=1e-5
)

optimizer.zero_grad()

loss.backward()

optimizer.step()


print("Backward: OK")
print("Optimizer step: OK")

print("=" * 70)
print("FOCAL + DINOV3 BACKWARD TEST SUCCESS")
print("=" * 70)