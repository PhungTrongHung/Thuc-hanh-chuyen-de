import sys
import torch
from types import SimpleNamespace

sys.path.insert(0, "src")

from input_utils.yaml_utils import load_yaml
from train_utils.model_selection import init_backbone_model
from models.FOCALModules import FOCAL


print("=" * 70)
print("TEST FOCAL + DINOV3")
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
# 2. Load MOD config
# ---------------------------------------------------------
config_path = r"src\data\MOD.yaml"

dataset_config = load_yaml(config_path)

print("Loaded config:", config_path)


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


print("Model:", args.model)
print("Framework:", args.learn_framework)


# ---------------------------------------------------------
# 4. Build DINOv3 backbone
# ---------------------------------------------------------
print("\n[1] Initializing DINOv3 backbone...")

backbone = init_backbone_model(args)

print("Backbone class:", type(backbone).__name__)


# ---------------------------------------------------------
# 5. Build FOCAL
# ---------------------------------------------------------
print("\n[2] Initializing FOCAL...")

model = FOCAL(
    args,
    backbone
).to(device)

print("FOCAL initialized successfully.")


# ---------------------------------------------------------
# 6. Create fake FOCAL frequency input
#
# MOD.yaml:
# location = shake
#
# audio:
#   channels = 2
#   num_segments = 10
#   spectrum_len = 1600
#
# seismic:
#   channels = 2
#   num_segments = 10
#   spectrum_len = 20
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


print("\n[3] Fake input shapes:")

for loc in fake_freq_input:
    for mod in fake_freq_input[loc]:

        print(
            loc,
            mod,
            fake_freq_input[loc][mod].shape
        )


# ---------------------------------------------------------
# 7. Test backbone only
# ---------------------------------------------------------
print("\n[4] Testing DINOv3 backbone...")

backbone.eval()

with torch.no_grad():

    backbone_features = backbone(
        fake_freq_input,
        class_head=False,
        proj_head=True
    )


print("\nBackbone outputs:")

for mod, feature in backbone_features.items():

    print(
        mod,
        feature.shape
    )


# ---------------------------------------------------------
# 8. Test full FOCAL forward
# ---------------------------------------------------------
print("\n[5] Testing FOCAL forward...")

model.eval()

with torch.no_grad():

    mod_features1, mod_features2 = model(
        fake_freq_input,
        fake_freq_input,
        proj_head=True
    )


print("\nFOCAL augmentation 1:")

for mod, feature in mod_features1.items():

    print(
        mod,
        feature.shape
    )


print("\nFOCAL augmentation 2:")

for mod, feature in mod_features2.items():

    print(
        mod,
        feature.shape
    )


print("\n" + "=" * 70)
print("FOCAL + DINOV3 FORWARD TEST SUCCESS")
print("=" * 70)