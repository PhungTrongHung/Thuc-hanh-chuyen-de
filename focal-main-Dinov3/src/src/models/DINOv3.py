import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel
from torch.nn import TransformerEncoderLayer

from models.FusionModules import TransformerFusionBlock


class DINOv3(nn.Module):
    """
    DINOv3 backbone dùng thay backbone SW-Transformer trong FOCAL.

    Giữ interface tương tự SW_Transformer:

        forward(freq_x, class_head=True, proj_head=False)

    class_head=False:
        return {
            modality_1: feature,
            modality_2: feature,
            ...
        }

    class_head=False, proj_head=True:
        return feature sau projector của FOCAL.

    class_head=True:
        return logits phục vụ supervised / finetuning.
    """

    def __init__(self, args):
        super().__init__()

        self.args = args

        # ---------------------------------------------------------
        # Thông tin dataset / FOCAL
        # ---------------------------------------------------------
        self.modalities = args.dataset_config["modality_names"]
        self.locations = args.dataset_config["location_names"]

        # Giữ config SW Transformer để tận dụng các thông số
        # loc_out_channels, loc_head_num, dropout_ratio...
        self.config = args.dataset_config["DINOv3"]

        self.focal_config = args.dataset_config["FOCAL"]

        # ---------------------------------------------------------
        # DINOv3 pretrained model
        # ---------------------------------------------------------
        self.model_name = self.config["model_name"]

        print("=" * 70)
        print("Initializing DINOv3 backbone")
        print("Model:", self.model_name)
        print("=" * 70)

        self.backbone = AutoModel.from_pretrained(
            self.model_name
        )
        if self.config.get("freeze_backbone", False):
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.dino_dim = self.backbone.config.hidden_size

        print("DINOv3 hidden size:", self.dino_dim)

        # ---------------------------------------------------------
        # Input adapters
        #
        # FOCAL input:
        # [B, C, time_interval, spectrum]
        #
        # DINOv3:
        # [B, 3, H, W]
        #
        # LazyConv2d tự xác định số channel đầu vào lần đầu forward.
        # ---------------------------------------------------------
        self.input_adapters = nn.ModuleDict()

        for loc in self.locations:

            self.input_adapters[loc] = nn.ModuleDict()

            for mod in self.modalities:

                self.input_adapters[loc][mod] = nn.LazyConv2d(
                    out_channels=3,
                    kernel_size=1,
                    stride=1,
                    padding=0
                )

        # ---------------------------------------------------------
        # DINO feature -> dimension FOCAL/SW đang sử dụng
        # ---------------------------------------------------------
        self.loc_out_channels = self.config["loc_out_channels"]

        self.feature_adapters = nn.ModuleDict()

        for loc in self.locations:

            self.feature_adapters[loc] = nn.ModuleDict()

            for mod in self.modalities:

                self.feature_adapters[loc][mod] = nn.Sequential(
                    nn.Linear(
                        self.dino_dim,
                        self.loc_out_channels
                    ),
                    nn.LayerNorm(
                        self.loc_out_channels
                    ),
                    nn.GELU()
                )

        # ---------------------------------------------------------
        # Nếu dataset có nhiều location:
        # giữ cách xử lý location gần giống SW_Transformer
        # ---------------------------------------------------------
        if len(self.locations) > 1:

            self.loc_context_layers = nn.ModuleDict()
            self.loc_fusion_layer = nn.ModuleDict()

            for mod in self.modalities:

                module_list = [

                    TransformerEncoderLayer(
                        d_model=self.loc_out_channels,
                        nhead=self.config["loc_head_num"],
                        dim_feedforward=self.loc_out_channels,
                        dropout=self.config["dropout_ratio"],
                        batch_first=True
                    )

                    for _ in range(
                        self.config["loc_block_num"]
                    )
                ]

                self.loc_context_layers[mod] = nn.Sequential(
                    *module_list
                )

                self.loc_fusion_layer[mod] = TransformerFusionBlock(
                    self.loc_out_channels,
                    self.config["loc_head_num"],
                    self.config["dropout_ratio"],
                    self.config["dropout_ratio"]
                )

        # ---------------------------------------------------------
        # FOCAL modality projectors
        #
        # SW_Transformer hiện tại cũng có:
        # loc_out_channels -> FOCAL emb_dim
        # ---------------------------------------------------------
        out_dim = self.focal_config["emb_dim"]

        self.mod_projectors = nn.ModuleDict()

        for mod in self.modalities:

            self.mod_projectors[mod] = nn.Sequential(

                nn.Linear(
                    self.loc_out_channels,
                    out_dim
                ),

                nn.ReLU(),

                nn.Linear(
                    out_dim,
                    out_dim
                )
            )

        # ---------------------------------------------------------
        # Modality fusion dùng cho supervised / finetuning
        # ---------------------------------------------------------
        self.mod_fusion_layers = TransformerFusionBlock(
            self.loc_out_channels,
            self.config["loc_head_num"],
            self.config["dropout_ratio"],
            self.config["dropout_ratio"]
        )

        self.sample_dim = self.loc_out_channels

        # ---------------------------------------------------------
        # Classification head
        # ---------------------------------------------------------
        if (
            self.args.train_mode == "supervised"
            or self.config["pretrained_head"] == "linear"
        ):

            self.class_layer = nn.Sequential(

                nn.Linear(
                    self.sample_dim,
                    self.args.dataset_config[
                        self.args.task
                    ]["num_classes"]
                )
            )

        else:

            self.class_layer = nn.Sequential(

                nn.Linear(
                    self.sample_dim,
                    self.config["fc_dim"]
                ),

                nn.GELU(),

                nn.Linear(
                    self.config["fc_dim"],
                    self.args.dataset_config[
                        self.args.task
                    ]["num_classes"]
                )
            )

    # =============================================================
    # Chuẩn hóa spectrogram
    # =============================================================

    def normalize_spectrogram(self, x):

        mean = x.mean(
            dim=(2, 3),
            keepdim=True
        )

        std = x.std(
            dim=(2, 3),
            keepdim=True
        )

        x = (x - mean) / (std + 1e-6)

        return x

    # =============================================================
    # Encode một location + modality bằng DINOv3
    # =============================================================

    def encode_one(self, x, loc, mod):

        """
        x:
            [B, C, I, S]

        output:
            [B, loc_out_channels]
        """

        # ---------------------------------------------
        # Normalize spectrogram
        # ---------------------------------------------
        x = self.normalize_spectrogram(x)

        # ---------------------------------------------
        # C channels -> 3 channels
        # ---------------------------------------------
        x = self.input_adapters[loc][mod](x)

        # ---------------------------------------------
        # Resize cho ViT
        #
        # Ban đầu dùng 112 để giảm VRAM.
        # Patch size 16:
        # 112 / 16 = 7 patches mỗi chiều.
        # ---------------------------------------------
        input_size = self.config["input_size"]
        
        x = F.interpolate(
            x,
            size=(input_size, input_size),
            mode="bilinear",
            align_corners=False
        )

        # ---------------------------------------------
        # DINOv3 forward
        # ---------------------------------------------
        outputs = self.backbone(
            pixel_values=x
        )

        # ---------------------------------------------
        # CLS token
        #
        # last_hidden_state:
        # [B, number_of_tokens, 384]
        #
        # token 0 = CLS
        # ---------------------------------------------
        cls_feature = outputs.last_hidden_state[:, 0, :]

        # ---------------------------------------------
        # 384 -> loc_out_channels
        # ---------------------------------------------
        feature = self.feature_adapters[loc][mod](
            cls_feature
        )

        return feature

    # =============================================================
    # Backbone feature extraction
    # =============================================================

    def forward_encoder(
        self,
        freq_x,
        class_head=True,
        proj_head=False
    ):

        # ---------------------------------------------------------
        # DINOv3 feature cho từng location / modality
        # ---------------------------------------------------------

        mod_loc_features = {
            mod: []
            for mod in self.modalities
        }

        for loc in self.locations:

            for mod in self.modalities:

                freq_input = freq_x[loc][mod]

                feature = self.encode_one(
                    freq_input,
                    loc,
                    mod
                )

                # [B, C] -> [B, 1, C]
                feature = feature.unsqueeze(1)

                mod_loc_features[mod].append(
                    feature
                )

        # ---------------------------------------------------------
        # Stack location features
        #
        # mỗi element:
        # [B, 1, num_locations, C]
        # ---------------------------------------------------------

        for mod in self.modalities:

            mod_loc_features[mod] = torch.stack(
                mod_loc_features[mod],
                dim=2
            )

        # ---------------------------------------------------------
        # Location fusion
        # ---------------------------------------------------------

        mod_features = []

        for mod in self.modalities:

            if len(self.locations) > 1:

                b, i, locs, c = (
                    mod_loc_features[mod].shape
                )

                mod_loc_input = (
                    mod_loc_features[mod]
                    .reshape(
                        b * i,
                        locs,
                        c
                    )
                )

                context_feature = (
                    self.loc_context_layers[mod](
                        mod_loc_input
                    )
                )

                context_feature = (
                    context_feature.reshape(
                        b,
                        i,
                        locs,
                        c
                    )
                )

                mod_feature = (
                    self.loc_fusion_layer[mod](
                        context_feature
                    )
                )

                mod_feature = mod_feature.flatten(
                    start_dim=1
                )

            else:

                mod_feature = (
                    mod_loc_features[mod]
                    .flatten(start_dim=1)
                )

            mod_features.append(
                mod_feature
            )

        # =========================================================
        # FOCAL pretraining path
        # =========================================================

        if not class_head:

            # ---------------------------------------------
            # projected modality feature
            # ---------------------------------------------
            if proj_head:

                sample_features = {}

                for i, mod in enumerate(
                    self.modalities
                ):

                    sample_features[mod] = (
                        self.mod_projectors[mod](
                            mod_features[i]
                        )
                    )

                return sample_features

            # ---------------------------------------------
            # raw encoder modality feature
            # ---------------------------------------------

            return dict(
                zip(
                    self.modalities,
                    mod_features
                )
            )

        # =========================================================
        # Supervised / finetuning path
        # =========================================================

        else:

            mod_features = torch.stack(
                mod_features,
                dim=1
            )

            # [B, modalities, C]
            # ->
            # [B, 1, modalities, C]

            mod_features = mod_features.unsqueeze(
                dim=1
            )

            sample_features = (
                self.mod_fusion_layers(
                    mod_features
                )
                .flatten(start_dim=1)
            )

            logits = self.class_layer(
                sample_features
            )

            return logits

    # =============================================================
    # Main forward
    # =============================================================

    def forward(
        self,
        freq_x,
        class_head=True,
        proj_head=False
    ):

        return self.forward_encoder(
            freq_x,
            class_head=class_head,
            proj_head=proj_head
        )