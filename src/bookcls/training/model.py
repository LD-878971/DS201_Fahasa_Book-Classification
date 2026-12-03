"""Swin-B + ViT5 encoder with visual / text / concat heads."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel

class CoverClassifier(nn.Module):
    def __init__(self, n_classes, img_name="swin_base_patch4_window7_224", txt_name="VietAI/vit5-base",
                 hidden=512, drop=0.2, p_moddrop=0.1, grad_ckpt=True):
        super().__init__()
        self.vis = timm.create_model(img_name, pretrained=True, num_classes=0)   # đặc trưng gộp: 1024-d
        self.txt = T5EncoderModel.from_pretrained(txt_name)                      # chỉ encoder, bỏ decoder
        if grad_ckpt:
            self.vis.set_grad_checkpointing(True)
            self.txt.gradient_checkpointing_enable()
        dv, dt = self.vis.num_features, self.txt.config.d_model
        self.ln_v, self.ln_t = nn.LayerNorm(dv), nn.LayerNorm(dt)
        self.head_v = nn.Sequential(nn.Dropout(drop), nn.Linear(dv, n_classes))
        self.head_t = nn.Sequential(nn.Dropout(drop), nn.Linear(dt, n_classes))
        self.head_m = nn.Sequential(nn.Dropout(drop), nn.Linear(dv + dt, hidden), nn.GELU(),
                                    nn.Dropout(drop), nn.Linear(hidden, n_classes))
        self.p_moddrop = p_moddrop

    def encode_text(self, input_ids, attention_mask):
        with torch.autocast("cuda", enabled=False):        # ViT5 chạy fp32: tránh NaN khi fp16 trên T4
            h = self.txt(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)  # mean pooling

    def forward(self, image, input_ids, attention_mask, has_text):
        fv = self.ln_v(self.vis(image).float())
        ft = self.ln_t(self.encode_text(input_ids, attention_mask))
        keep_v = torch.ones_like(has_text, dtype=fv.dtype)
        keep_t = has_text.to(fv.dtype)                     # OCR rỗng -> zero nhánh text của head M
        if self.training and self.p_moddrop > 0:           # modality dropout, chỉ cho head M
            r = torch.rand(fv.size(0), device=fv.device)
            keep_v = keep_v * (r >= self.p_moddrop).to(fv.dtype)                       # r < p      : bỏ ảnh
            keep_t = keep_t * ((r < self.p_moddrop) | (r >= 2 * self.p_moddrop)).to(fv.dtype)  # p<=r<2p: bỏ text
        zm = torch.cat([fv * keep_v.unsqueeze(1), ft * keep_t.unsqueeze(1)], dim=1)
        return {"v": self.head_v(fv), "t": self.head_t(ft), "m": self.head_m(zm)}


def multi_loss(out, y, has_text, class_w, weights=(1.0, 1.0, 1.0), mask_text_loss=True):
    def ce(lg, t):
        w = class_w.to(device=lg.device, dtype=lg.dtype) if class_w is not None else None
        return F.cross_entropy(lg, t, weight=w)

    lv, lm = ce(out["v"], y), ce(out["m"], y)
    if mask_text_loss:   # text head learns only from samples with text
        lt = ce(out["t"][has_text], y[has_text]) if has_text.any() else out["t"].sum() * 0.0
    else:
        lt = ce(out["t"], y)
    return weights[0] * lv + weights[1] * lt + weights[2] * lm, {
        "v": lv.item(),
        "t": float(lt),
        "m": lm.item(),
    }


def build_model(cfg, n_classes):
    return CoverClassifier(n_classes, img_name=cfg["image_model"], txt_name=cfg["text_model"],
                           hidden=cfg["hidden"], drop=cfg["dropout"],
                           p_moddrop=cfg["modality_dropout"], grad_ckpt=cfg["grad_checkpointing"])
