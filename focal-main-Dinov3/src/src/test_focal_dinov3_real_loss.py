import sys
import torch
from types import SimpleNamespace

sys.path.insert(0, "src")

from input_utils.yaml_utils import load_yaml
from train_utils.model_selection import init_backbone_model
from models.FOCALModules import FOCAL
from models.loss import FOCALLoss


print("=" * 70)
print("TEST FOCAL + DINOV3 + REAL FOCAL LOSS")
print("=" * 70)


# ---------------------------------------------------------
# 1. Device
# ---------------------------------------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------------------------------------------------
# 2. Load config
# ---------------------------------------------------------
config_path = r"src\data\MOD.yaml"

dataset_config = load_yaml(config_path)


# ---------------------------------------------------------
# 3. Fake args
# ---------------------------------------------------------
args = SimpleNamespace()

args.dataset = "MOD"
args.model = "DINOv3"
args.learn_framework = "FOCAL"

args.train_mode = "contrastive"
args.stage = "pretrain"

args.task = "vehicle_classification"

args.dataset_config = dataset_config

args.device = device

# FOCALLoss có dùng args.tag
args.tag = None


# ---------------------------------------------------------
# 4. Build backbone + FOCAL
# ---------------------------------------------------------
print("\n[1] Initializing DINOv3 backbone...")

backbone = init_backbone_model(args)

print("Backbone:", type(backbone).__name__)


print("\n[2] Initializing FOCAL...")

model = FOCAL(
    args,
    backbone
).to(device)

loss_func = FOCALLoss(args).to(device)


# ---------------------------------------------------------
# 5. Fake batch
#
# seq_len = 4
#
# cần >= 2 sequence
# => 2 x 4 = 8 samples
# ---------------------------------------------------------
seq_len = dataset_config["seq_len"]

num_sequences = 2

batch_size = seq_len * num_sequences

print("\nseq_len:", seq_len)
print("num_sequences:", num_sequences)
print("total samples:", batch_size)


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
# 6. Forward
# ---------------------------------------------------------
print("\n[3] Forward FOCAL...")

model.train()

features1, features2 = model(
    x1,
    x2,
    proj_head=True
)


print("\nFeature shapes:")

for mod in features1:
    print(
        mod,
        features1[mod].shape
    )


# ---------------------------------------------------------
# 7. Real FOCAL loss
# ---------------------------------------------------------
print("\n[4] Computing real FOCAL loss...")

loss = loss_func(
    features1,
    features2
)

print(
    "FOCAL loss:",
    loss.item()
)


if not torch.isfinite(loss):
    raise RuntimeError(
        "FOCAL loss is NaN or Inf."
    )


# ---------------------------------------------------------
# 8. Backward
# ---------------------------------------------------------
print("\n[5] Backward...")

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

print("Backward: OK")

optimizer.step()

print("Optimizer step: OK")


print("\n" + "=" * 70)
print("REAL FOCAL LOSS TEST SUCCESS")
print("=" * 70)