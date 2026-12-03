import torch


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys, hs = {"v": [], "t": [], "m": []}, [], []
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(b["image"], b["input_ids"], b["attention_mask"], b["has_text"])
        for k in logits:
            logits[k].append(out[k].float().cpu())
        ys.append(b["y"].cpu())
        hs.append(b["has_text"].cpu())
    return {k: torch.cat(v).numpy() for k, v in logits.items()}, torch.cat(ys).numpy(), torch.cat(hs).numpy()
