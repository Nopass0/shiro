"""Adversarial mel fine-tuning. No discriminator is shipped at inference."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from shira.mel_model import load
from shira.train_mel import batches, epoch


class Judge(nn.Module):
    def __init__(self, bins, frequency=False):
        super().__init__()
        self.frequency = frequency
        if frequency:
            layers = [
                nn.Conv2d(1, 32, 5, padding=2, stride=(1, 2)),
                nn.Conv2d(32, 64, 5, padding=2, stride=2),
                nn.Conv2d(64, 96, 5, padding=2, stride=2),
                nn.Conv2d(96, 128, 3, padding=1, stride=2),
                nn.Conv2d(128, 1, 3, padding=1),
            ]
        else:
            layers = [
                nn.Conv1d(bins, 128, 3, padding=1),
                nn.Conv1d(128, 192, 5, padding=2, stride=2),
                nn.Conv1d(192, 256, 5, padding=2, stride=2),
                nn.Conv1d(256, 256, 5, padding=2, stride=2),
                nn.Conv1d(256, 1, 3, padding=1),
            ]
        self.body = nn.ModuleList(layers)

    def forward(self, mel):
        x = mel[:, None] if self.frequency else mel.transpose(1, 2)
        feats = []
        for layer in self.body[:-1]:
            x = F.leaky_relu(layer(x), 0.15)
            feats.append(x)
        return self.body[-1](x).float(), feats


def adversarial(models, real, fake):
    d = g = match = 0
    for judge in models:
        scores, _ = judge(torch.cat((real.detach(), fake.detach()), 0))
        pos, neg = scores.chunk(2)
        d = d + 0.5 * ((pos - 1).square().mean() + neg.square().mean())
        judge.requires_grad_(False)
        score, feats = judge(torch.cat((real, fake), 0))
        g = g + (score.chunk(2)[1] - 1).square().mean()
        for f in feats:
            a, b = f.float().chunk(2)
            match = match + (a - b).abs().mean() / a.detach().abs().mean().clamp_min(
                0.04
            )
        judge.requires_grad_(True)
    return d / len(models), g / len(models), match / (len(models) * 4)


def generate(net, batch, gen, k, temp, amp):
    ids, hints, style, _, valid, indices, phase, mask, mel = batch
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        x, _ = net.encode(ids, hints, style, valid)
        cond, prior = net.condition(x, indices, phase, mask)
        spec = torch.randn(prior.shape, generator=gen, device=ids.device) * temp
        for j in range(k):
            t = spec.new_full((len(ids), 1, 1), j / k)
            v = net.predict(cond, spec, t, mask[:, ::2])
            spec = spec + v.float() / k
        if net.config["residual"]:
            spec = prior.float() + spec * 0.5
    real = mel.float().reshape(len(ids), -1, 100)
    fake = spec.reshape_as(real)
    return real * mask, fake * mask, mask


def interleaving(real, fake, mask):
    """Match the batch's mean signed high-pass residual on voiced frames.
    This targets systematic differences between even/odd output channels of
    the two-frame decoder while retaining independent phonetic transitions.
    """
    center = real[:, 1:-1, :22].amax(2)
    weights = torch.sigmoid(10.0 * (center - 1.14)) * mask[:, 2:, 0]
    parity = (torch.arange(1, real.size(1) - 1, device=real.device) % 2) * -2 + 1
    count = weights.sum().clamp_min(1.0)
    err = fake - real
    impulse = err[:, 1:-1] - (err[:, 2:] + err[:, :-2]) * 0.5
    residual = (impulse * (parity * weights).unsqueeze(-1)).sum((0, 1)) / count
    return residual.square().mean()


def spec_metrics(real, fake, mask):
    def mean(x):
        return (x.mean(-1, keepdim=True) * mask).sum() / mask.sum()

    error = mean((real - fake).abs())
    detail_r = real[:, :, 1:] - real[:, :, :-1]
    detail_f = fake[:, :, 1:] - fake[:, :, :-1]
    dynamics = (mean(detail_r.abs()) - mean(detail_f.abs())).abs()
    timbre = (real.mean(1) - fake.mean(1)).abs().mean()
    return torch.stack((error, dynamics, timbre))


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=a.device).manual_seed(a.seed)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    amp = a.device == "cuda"
    net = load(a.init).train().to(a.device)
    net.requires_grad_(False)
    for key, layer in net.named_children():
        if key in {"flow", "noise", "time", "velocity", "reinject"} or (
            a.mid and key in {"mid", "mid_norm", "guess", "pair"}
        ):
            layer.requires_grad_(True)
    for part in net.modules():
        if isinstance(part, nn.Dropout):
            part.p = 0.0
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    judged = nn.ModuleList([Judge(100), Judge(100, True)]).to(a.device)
    if a.wave:
        from .wave_objective import WaveJudge, probes, range_loss, vocoder

        voc = vocoder(a.vocos, a.device)
        wave_judge = WaveJudge().to(a.device)
    data, digests = batches(
        a.source, a.device, a.limit, net.config.get("acting", False), a.studio_copies
    )
    params = [p for p in net.parameters() if p.requires_grad]
    avg = [
        b
        for p, b in zip(net.parameters(), ema.parameters(), strict=True)
        if p.requires_grad
    ]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.8, 0.98), fused=amp)
    dopt = torch.optim.AdamW(
        list(judged.parameters()) + (list(wave_judge.parameters()) if a.wave else []),
        lr=a.dlr,
        betas=(0.5, 0.95),
        fused=amp,
    )
    count = sum(p.numel() for p in params)
    stats = {
        "config": vars(a),
        "base": hashlib.sha256(a.init.read_bytes()).hexdigest(),
        "parameters": count,
        "shards": digests,
        "scores": [],
    }
    print("loaded", count, flush=True)
    it = iter(())
    running = []
    for step in range(a.steps + 1):
        if step:
            b = next(it, None)
            if b is None:
                it = epoch(data["train"], a.batch, rng, True)
                b = next(it)
            for optimizer, lr in [(opt, a.lr), (dopt, a.dlr)]:
                optimizer.param_groups[0]["lr"] = (
                    lr
                    * min(step / 100, 1)
                    * (0.25 + 0.75 * math.cos(math.pi * step / (2 * a.steps)) ** 2)
                )
                optimizer.zero_grad(set_to_none=True)
            real, fake, mask = generate(net, b, gen, a.k, a.temp, amp)
            v = spec_metrics(real, fake, mask)
            # Random, aligned excerpts. Exclude right padding where possible.
            offsets = (
                (mask.sum((1, 2)) - 96).clamp_min(0)
                * torch.rand(len(real), device=a.device, generator=gen)
            ).long()
            if a.closure > 0:
                # Uniform crops rarely contain a phrase's last syllable. Aim
                # a fraction at the end, accounting for variable trailing quiet.
                with torch.no_grad():
                    t = torch.arange(real.size(1), device=a.device)[None]
                    power = real.amax(-1)
                    audible = (power > 0.25) & mask[..., 0].bool()
                    last = (t * audible).amax(-1)
                    jitter = torch.randint(5, 22, (len(real),), device=a.device)
                    end = (last - 96 + jitter).clamp_min(0)
                    end = torch.minimum(
                        end, (mask.sum((1, 2)).long() - 96).clamp_min(0)
                    )
                    select = (
                        torch.rand(len(real), generator=gen, device=a.device)
                        < a.closure
                    )
                    offsets = torch.where(select, end, offsets)
            row = offsets[:, None] + torch.arange(96, device=a.device)
            row = row[:, :, None].expand(-1, -1, 100)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                d, g, m = adversarial(judged, real.gather(1, row), fake.gather(1, row))
            loss = 3 * v[0] + 0.7 * v[1] + 0.6 * v[2] + a.adv * g + a.fm * m
            extra = []
            if a.wave:
                pair = torch.cat((real.gather(1, row), fake.gather(1, row)))
                feat, meas = probes(voc, pair)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    wd, wg, wm = adversarial([wave_judge], *feat.chunk(2))
                d = d + wd
                loss = loss + a.wave * (
                    1.25 * meas[0]
                    + 0.1 * meas[1]
                    + 0.12 * meas[2]
                    + 0.28 * wg
                    + 0.12 * wm
                )
                extra = [wd, wg, wm, *meas]
                if a.range_loss:
                    bands = range_loss(voc, pair)
                    loss = loss + a.range_loss * (
                        0.09 * bands[0]
                        + 0.08 * bands[1]
                        + 0.055 * bands[2]
                        + 1.75 * bands[3]
                    )
                    extra.extend(bands)
                if a.colour:
                    from .wave_colour import colour

                    measured = colour(voc, pair)
                    loss = loss + a.colour * (
                        0.065 * measured[0]
                        + 0.065 * measured[1]
                        + 0.040 * measured[2]
                        + 4.25 * measured[3]
                        + 0.065 * measured[4]
                        + 0.18 * measured[5]
                    )
                    extra.extend(measured)
            if a.interleave:
                ripple = interleaving(real, fake, mask)
                loss = loss + a.interleave * ripple
                extra.append(ripple)
            d.backward()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(judged.parameters(), 2.0)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            if a.wave:
                torch.nn.utils.clip_grad_norm_(wave_judge.parameters(), 2.0)
            dopt.step()
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(avg, params, max(0.02, 2 / (step + 1)))
            running.append(torch.stack([d, g, m, loss, *extra]).detach())
        if step % a.every and step not in a.keep and step != a.steps:
            continue
        metrics = []
        with torch.no_grad():
            valgen = torch.Generator(device=a.device).manual_seed(372)
            for j, b in enumerate(epoch(data["valid"], a.batch, rng, False)):
                if j >= a.validation:
                    break
                real, fake, mask = generate(ema, b, valgen, a.k, a.temp, amp)
                metrics.append(spec_metrics(real, fake, mask))
        values = torch.stack(metrics).mean(0).tolist()
        fit = torch.stack(running).mean(0).tolist() if running else None
        if not math.isfinite(sum(values) + sum(fit or [])):
            raise FloatingPointError("training diverged")
        running.clear()
        score = {
            "step": step,
            "valid": values,
            "fit": fit,
            "wall": round(time.monotonic() - start, 2),
        }
        print(
            step,
            [round(x, 5) for x in values],
            [round(x, 4) for x in fit or []],
            score["wall"],
            flush=True,
        )
        stats["scores"].append(score)
        if step in a.keep or step == a.steps:
            tensors = {
                k: v.detach().cpu().half().contiguous()
                for k, v in ema.state_dict().items()
            }
            save_file(
                tensors,
                out / f"step{step}.safetensors",
                metadata={"config": json.dumps(net.config), "step": str(step)},
            )
        (out / "log.tmp").write_text(json.dumps(stats, default=str, indent=2))
        (out / "log.tmp").replace(out / "report.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, default=Path("runs/mel2/step7600.safetensors"))
    p.add_argument(
        "--source",
        type=Path,
        nargs="+",
        default=[Path("runs/shards"), Path("runs/names")],
    )
    p.add_argument("--out", type=Path, default=Path("runs/refine"))
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=931)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=0.000045)
    p.add_argument("--dlr", type=float, default=0.00016)
    p.add_argument("--temp", type=float, default=0.72)
    p.add_argument("--adv", type=float, default=0.65)
    p.add_argument("--fm", type=float, default=0.75)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--validation", type=int, default=48)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--every", type=int, default=250)
    p.add_argument("--keep", type=int, nargs="*", default=[])
    p.add_argument("--studio-copies", type=int, default=1)
    p.add_argument("--mid", action="store_true")
    p.add_argument("--wave", type=float, default=0.0)
    p.add_argument("--vocos", type=Path, default=Path("data/raw/f5"))
    p.add_argument("--range-loss", type=float, default=0.0)
    p.add_argument("--colour", type=float, default=0.0)
    p.add_argument("--interleave", type=float, default=0.0)
    p.add_argument("--closure", type=float, default=0.0)
    args = p.parse_args()
    if (args.range_loss or args.colour) and not args.wave:
        p.error("--range-loss and --colour require --wave")
    if not (0 <= args.closure <= 1):
        p.error("--closure must be a fraction")
    run(args)


if __name__ == "__main__":
    main()
