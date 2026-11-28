import sys
import torch
from types import SimpleNamespace

sys.path.insert(0, "src")

from input_utils.yaml_utils import load_yaml
from train_utils.model_selection import init_backbone_model
from models.FOCALModules import FOCAL, split_features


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
print("TEST FOCAL + DINOV3 + SPLIT FEATURES")
print("=" * 70)


# ---------------------------------------------------------
# Backbone
# ---------------------------------------------------------
backbone = init_backbone_model(args)

model = FOCAL(
    args,
    backbone
).to(device)


# ---------------------------------------------------------
# Fake MOD frequency input
# ---------------------------------------------------------
batch_size = 1

fake_freq_input = {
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
# FOCAL forward
# ---------------------------------------------------------
model.eval()

with torch.no_grad():

    mod_features1, mod_features2 = model(
        fake_freq_input,
        fake_freq_input,
        proj_head=True
    )


# ---------------------------------------------------------
# Split shared / private
# ---------------------------------------------------------
split1 = split_features(mod_features1)
split2 = split_features(mod_features2)


print("\nAugmentation 1:")

for mod in split1:

    print(
        mod,
        "shared:",
        split1[mod]["shared"].shape,
        "private:",
        split1[mod]["private"].shape
    )


print("\nAugmentation 2:")

for mod in split2:

    print(
        mod,
        "shared:",
        split2[mod]["shared"].shape,
        "private:",
        split2[mod]["private"].shape
    )


print("\n" + "=" * 70)
print("SPLIT FEATURES TEST SUCCESS")
print("=" * 70)