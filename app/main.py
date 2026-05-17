import io
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from PIL import Image
from fastapi import Request, FastAPI, UploadFile, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="HTSC Phase Diagram Analyzer — U-Net")
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
UNET_DIR = PROJECT_DIR / "UNET"
MODEL_PATH = UNET_DIR / "best_regressor.pt"
SCALER_PATH = UNET_DIR / "target_scaler.joblib"
CONFIG_PATH = UNET_DIR / "run_config.json"


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Не найден файл конфигурации: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


CONFIG = load_config()
TARGET_COLUMNS = CONFIG.get("TARGET_COLUMNS", ["D", "V", "tb", "tp"])
IMAGE_SIZE = int(CONFIG.get("IMAGE_SIZE", 256))
BASE_CHANNELS = int(CONFIG.get("BASE_CHANNELS", 28))
DEPTH = int(CONFIG.get("DEPTH", 4))
DROPOUT = float(CONFIG.get("DROPOUT", 0.03))
USE_COORD_CHANNELS = bool(CONFIG.get("USE_COORD_CHANNELS", True))
IN_CHANNELS = int(CONFIG.get("IN_CHANNELS", 5 if USE_COORD_CHANNELS else 3))
PROJECTION_CHANNELS = int(CONFIG.get("MULTISCALE_PROJECTION_CHANNELS", 128))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, dropout=dropout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feat = self.conv(x)
        down = self.pool(feat)
        return feat, down


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ScaleProjectionBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.projection(x)


class FastUNetEncoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=16, depth=3, dropout=0.1):
        super().__init__()
        chs = [base_channels * (2 ** i) for i in range(depth)]
        self.depth = depth
        self.downs = nn.ModuleList()
        prev = in_channels

        for ch in chs:
            self.downs.append(DownBlock(prev, ch, dropout=dropout))
            prev = ch

        self.bottleneck = ConvBlock(chs[-1], chs[-1] * 2, dropout=dropout)
        self.out_channels = chs[-1] * 2
        self.skip_channels = chs

    def forward(self, x):
        skips = []
        for down in self.downs:
            feat, x = down(x)
            skips.append(feat)
        x = self.bottleneck(x)
        return x, skips


class FastUNetRegressor(nn.Module):
    def __init__(
        self,
        out_dim=4,
        in_channels=3,
        base_channels=16,
        depth=3,
        dropout=0.1,
        projection_channels=64,
    ):
        super().__init__()
        self.encoder = FastUNetEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            depth=depth,
            dropout=dropout,
        )

        skip_chs = self.encoder.skip_channels[::-1]
        bottleneck_ch = self.encoder.out_channels

        self.ups = nn.ModuleList()
        self.decoder_out_channels = []
        current_ch = bottleneck_ch

        for skip_ch in skip_chs:
            out_ch = max(skip_ch, base_channels)
            self.ups.append(UpBlock(current_ch, skip_ch, out_ch, dropout=dropout))
            self.decoder_out_channels.append(out_ch)
            current_ch = out_ch

        feature_channels = [bottleneck_ch] + self.decoder_out_channels

        self.scale_projections = nn.ModuleList([
            ScaleProjectionBlock(ch, projection_channels, dropout=dropout * 0.5)
            for ch in feature_channels
        ])
        self.scale_gate_logits = nn.Parameter(torch.zeros(len(feature_channels)))
        self.pool = nn.AdaptiveAvgPool2d(1)
        multiscale_feature_dim = projection_channels * len(feature_channels)

        self.head = nn.Sequential(
            nn.LayerNorm(multiscale_feature_dim),
            nn.Linear(multiscale_feature_dim, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, out_dim),
        )

    def _gap_flatten(self, feature_map):
        return torch.flatten(self.pool(feature_map), 1)

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        feature_maps = [bottleneck]
        x = bottleneck
        for up, skip in zip(self.ups, skips[::-1]):
            x = up(x, skip)
            feature_maps.append(x)

        scale_gates = 0.25 + 1.5 * torch.sigmoid(self.scale_gate_logits)
        pooled_features = []
        for idx, (feature_map, projection) in enumerate(zip(feature_maps, self.scale_projections)):
            projected = projection(feature_map)
            pooled = self._gap_flatten(projected) * scale_gates[idx]
            pooled_features.append(pooled)

        x = torch.cat(pooled_features, dim=1)
        return self.head(x)


def build_model():
    model = FastUNetRegressor(
        out_dim=len(TARGET_COLUMNS),
        in_channels=IN_CHANNELS,
        base_channels=BASE_CHANNELS,
        depth=DEPTH,
        dropout=DROPOUT,
        projection_channels=PROJECTION_CHANNELS,
    )
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл модели: {MODEL_PATH}. "
            "Скопируйте best_regressor.pt в папку UNET."
        )
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


def load_scaler():
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл scaler: {SCALER_PATH}. "
            "Скопируйте target_scaler.joblib в папку UNET."
        )
    return joblib.load(SCALER_PATH)


MODEL = build_model()
TARGET_SCALER = load_scaler()
_coord_cache = {}


def get_coord_channels(image_size: int) -> torch.Tensor:
    if image_size not in _coord_cache:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, image_size, dtype=np.float32),
            np.linspace(-1.0, 1.0, image_size, dtype=np.float32),
            indexing="ij",
        )
        coords = np.stack([xx, yy], axis=0)
        _coord_cache[image_size] = torch.from_numpy(coords)
    return _coord_cache[image_size]


def preprocess_image(content: bytes) -> torch.Tensor:
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Файл не является изображением: {exc}")

    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.uint8)
    rgb = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)

    if USE_COORD_CHANNELS:
        coords = get_coord_channels(IMAGE_SIZE)
        x = torch.cat([rgb, coords], dim=0)
    else:
        x = rgb

    return x.unsqueeze(0).to(DEVICE)


@torch.inference_mode()
def predict_parameters(content: bytes):
    x = preprocess_image(content)
    with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        pred_scaled = MODEL(x).detach().cpu().numpy()
    pred = TARGET_SCALER.inverse_transform(pred_scaled)[0]
    return {
        "D": float(pred[0]),
        "V": float(pred[1]),
        "tb": float(pred[2]),
        "tp": float(pred[3]),
    }


@app.get("/")
async def root(request: Request):
    return templates.TemplateResponse(
        name="index.html",
        context={"request": request, "device": str(DEVICE)},
    )


@app.post("/calculate-parameters")
async def calculate_parameters(file: UploadFile):
    content = await file.read()
    params = predict_parameters(content)
    print(params)
    print(file.filename)
    return {"params": params}
