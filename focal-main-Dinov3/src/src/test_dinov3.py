import torch
from transformers import AutoModel


MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"


print("=" * 60)
print("TEST DINOV3")
print("=" * 60)


# -------------------------------------------------
# 1. Device
# -------------------------------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# -------------------------------------------------
# 2. Load DINOv3
# -------------------------------------------------
print("\nLoading DINOv3 ViT-S/16...")

model = AutoModel.from_pretrained(
    MODEL_NAME
)

model = model.to(device)
model.eval()

print("Load DINOv3: OK")


# -------------------------------------------------
# 3. Model information
# -------------------------------------------------
print("\nModel class:")
print(type(model).__name__)

print("\nConfig:")
print("hidden_size:", model.config.hidden_size)
print("num_hidden_layers:", model.config.num_hidden_layers)
print("num_attention_heads:", model.config.num_attention_heads)
print("patch_size:", model.config.patch_size)


# -------------------------------------------------
# 4. Fake image
# -------------------------------------------------
x = torch.randn(
    1,
    3,
    224,
    224
).to(device)

print("\nInput shape:")
print(x.shape)


# -------------------------------------------------
# 5. Forward
# -------------------------------------------------
with torch.no_grad():
    outputs = model(pixel_values=x)


print("\nlast_hidden_state:")
print(outputs.last_hidden_state.shape)


# CLS token
cls_feature = outputs.last_hidden_state[:, 0]

print("\nCLS feature:")
print(cls_feature.shape)


print("\n" + "=" * 60)
print("DINOV3 TEST SUCCESS")
print("=" * 60)