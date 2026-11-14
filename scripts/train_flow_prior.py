"""Train the flow-matching image prior (src/landcover/flow_prior.py) on train/ only.

  uv run python scripts/train_flow_prior.py --out outputs/flow_prior/w64 --steps 40000

All train images live on the GPU as uint8 (18,900 × 3 × 64 × 64 ≈ 232 MB), augmented there with random flips and
90° rotations (land cover has no up direction), so the CPU stays idle. Logs log.jsonl every 100 steps (loss, EMA loss
on a fixed validation batch, sec/step); saves ckpt.pt (raw + EMA weights) every --save-every steps and at the end, and
a diagnostic sample sheet samples.png (never used as training data). --resume continues from ckpt.pt.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from landcover import flow_prior  # noqa: E402
from landcover.evalset import data_root  # noqa: E402


def load_train(root: Path) -> torch.Tensor:
    df = pd.read_csv(root / "train.csv", dtype=str)
    x = np.stack([np.asarray(Image.open(root / "train" / f).convert("RGB")) for f in df["filename"]])
    if x.shape[1:] != (64, 64, 3):
        raise ValueError(f"unexpected train image shape {x.shape}")
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random horizontal flip + random k·90° rotation, per batch (one draw per call keeps it cheap)."""
    k = int(torch.randint(4, (1,), generator=gen))
    x = torch.rot90(x, k, dims=(2, 3))
    return x.flip(3) if bool(torch.randint(2, (1,), generator=gen)) else x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40_000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--sample-steps", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-train", type=int, default=None, help="debug: use only the first N train images")
    args = p.parse_args()
    if args.steps < 1 or args.batch < 1:
        p.error("--steps and --batch must be ≥ 1")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    train = load_train(data_root())[: args.max_train].to(device)
    gen = torch.Generator().manual_seed(args.seed)
    gpu_gen = torch.Generator(device=device).manual_seed(args.seed)
    arch = {"width": args.width}
    net = flow_prior.VelocityUNet(**arch).to(device)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    start = 0
    ckpt_path = args.out / "ckpt.pt"
    if args.resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        print(f"resumed at step {start}", flush=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=1))
    n_params = sum(q.numel() for q in net.parameters())
    print(f"train images {len(train)}, velocity net {n_params / 1e6:.2f} M params", flush=True)
    val_gen = torch.Generator(device=device).manual_seed(12345)
    val_x = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(1))[:512].to(device)].float() / 255

    def save(step: int) -> None:
        torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                    "arch": arch}, ckpt_path)

    log = (args.out / "log.jsonl").open("a")
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        idx = torch.randint(len(train), (args.batch,), generator=gpu_gen, device=device)
        x = augment(train[idx], gen).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = flow_prior.fm_loss(net, x, gpu_gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - args.ema)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        if step % 100 == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                val = flow_prior.fm_loss(ema, val_x, val_gen.manual_seed(12345)).item()
            rec = {"step": step, "loss": round(loss.item(), 5), "ema_val_loss": round(val, 5),
                   "sec_per_step": round((time.time() - t0) / 100, 4)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 1000 == 0:
                print(json.dumps(rec), flush=True)
            t0 = time.time()
        if step % args.save_every == 0:
            save(step)
    save(args.steps)
    with torch.no_grad():
        z = torch.randn(64, 3, 64, 64, generator=torch.Generator(device=device).manual_seed(0), device=device)
        s = flow_prior.sample(ema, z, args.sample_steps)
        grid = (s.view(8, 8, 3, 64, 64).permute(0, 3, 1, 4, 2).reshape(512, 512, 3) * 255).round().byte().cpu()
        Image.fromarray(grid.numpy()).save(args.out / "samples.png")
        # round trip: invert real val images, re-sample, report pixel error (how well z can represent a real start)
        rt = flow_prior.sample(ema, flow_prior.invert(ema, val_x[:64], args.sample_steps), args.sample_steps)
        err = (rt - val_x[:64]).abs().mean().item()
    (args.out / "summary.json").write_text(json.dumps({"steps": args.steps, "round_trip_mae": err}, indent=1))
    print(json.dumps({"done": args.steps, "round_trip_mae": round(err, 4)}), flush=True)


if __name__ == "__main__":
    main()
