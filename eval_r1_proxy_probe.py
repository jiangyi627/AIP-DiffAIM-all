"""Local 8 GB R1 probe; no changes to DiffAIM sources or original images.

Run with D:/conda_envs/dl_study/python.exe -X utf8 eval_r1_proxy_probe.py.
Add --light-timesteps to evaluate only t=50/75/100/125 and append the report.
The existing evaluation script supplies preprocessing, FR loading and metrics.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.dont_write_bytecode = True

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "DiffAIM"
WORK = ROOT / "ccfa-workfiles/experiments/r1-proxy-probe"
REPORT = ROOT / "research_docs/r1_proxy_probe_report.md"
NAMES = ["T2_LightPurify", "T3_HeavyPurify", "Cand_VAE_Roundtrip",
         "Cand_1Step_UNet_t150", "Cand_1Step_UNet_t250"]
SEED = 42


def load_reference(path):
    spec = importlib.util.spec_from_file_location("pre_robustness_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resize(x, size, mode):
    return F.interpolate(x, size=(size, size), mode=mode, align_corners=False)


def bilateral(x):
    patches = F.unfold(F.pad(x, (3, 3, 3, 3), mode="reflect"), 7)
    patches = patches.reshape(1, 3, 49, 128, 128)
    coords = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
    distance = coords[:, None].square() + coords[None, :].square()
    spatial = (-distance.flatten() / (2 * 2.0**2)).exp().view(1, 1, 49, 1, 1)
    color = (patches - x.unsqueeze(2)).square().sum(1, keepdim=True)
    weights = spatial * (-color / (2 * 0.15**2)).exp()
    return (weights * patches).sum(2) / weights.sum(2)


def dual_adjoint(py, px):
    # Adjoint of forward differences with zero normal flux at the boundary.
    out = -py - px
    out[..., 1:, :] += py[..., :-1, :]
    out[..., :, 1:] += px[..., :, :-1]
    return out


def tv_chambolle(x):
    py, px = torch.zeros_like(x), torch.zeros_like(x)
    for _ in range(5):
        out = x + dual_adjoint(py, px)
        gy = F.pad(out[..., 1:, :] - out[..., :-1, :], (0, 0, 0, 1))
        gx = F.pad(out[..., :, 1:] - out[..., :, :-1], (0, 1, 0, 0))
        denominator = 1 + (0.25 / 0.08) * (gx.square() + gy.square()).sqrt()
        py = (py - 0.25 * gy) / denominator
        px = (px - 0.25 * gx) / denominator
    return x + dual_adjoint(py, px)


def smooth_chroma(x):
    u = ((x + 1) * 0.5).clamp(0, 1)
    r, g, b = u.split(1, dim=1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = (b - y) / 1.772 + 0.5
    cr = (r - y) / 1.402 + 0.5
    coords = torch.arange(-2, 3, device=x.device, dtype=x.dtype)
    gaussian = (-coords.square() / 2).exp()  # sigma=1.0; roadmap specifies only k=5.
    kernel = gaussian[:, None] * gaussian[None, :]
    kernel = (kernel / kernel.sum()).expand(2, 1, 5, 5)
    chroma = F.conv2d(F.pad(torch.cat((cb, cr), 1), (2, 2, 2, 2), mode="reflect"),
                      kernel, groups=2)
    cb, cr = (chroma - 0.5).split(1, dim=1)
    r = y + 1.402 * cr
    b = y + 1.772 * cb
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.cat((r, g, b), 1).clamp(0, 1) * 2 - 1


def light_purify(x, generator):
    sigma = torch.empty((), device=x.device).uniform_(0.04, 0.08, generator=generator)
    low = resize(x, 128, "bilinear")
    low = (low + sigma * torch.randn(low.shape, generator=generator, device=x.device)).clamp(-1, 1)
    return resize(bilateral(low), 512, "bicubic").clamp(-1, 1), {"sigma": sigma.item()}


def heavy_purify(x, generator):
    r = (64, 96)[torch.randint(2, (), generator=generator, device=x.device).item()]
    sigma = torch.empty((), device=x.device).uniform_(0.10, 0.16, generator=generator)
    low = resize(x, r, "bilinear")
    low = (low + sigma * torch.randn(low.shape, generator=generator, device=x.device)).clamp(-1, 1)
    out = smooth_chroma(tv_chambolle(resize(low, 128, "bicubic")))
    return resize(out, 512, "bicubic").clamp(-1, 1), {"sigma": sigma.item(), "r": r}


def save_output(x, name, stem):
    assert not torch.is_grad_enabled()
    assert x.shape == (1, 3, 512, 512) and torch.isfinite(x).all()
    assert x.min() >= -1 and x.max() <= 1
    arr = ((x[0].float().cpu().permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
    Image.fromarray(arr).save(WORK / "images" / name / f"{stem}.png")


def free_cuda():
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def self_test(device, ref):
    x = torch.zeros(1, 3, 512, 512, device=device)
    assert torch.allclose(bilateral(x[..., :128, :128]), x[..., :128, :128])
    assert torch.allclose(smooth_chroma(x), x, atol=1e-6)
    assert torch.equal(tv_chambolle(x), x)
    noisy = torch.randn(1, 3, 32, 32, device=device) * 0.1
    denoised = tv_chambolle(noisy)
    def energy(u):
        gy = F.pad(u[..., 1:, :] - u[..., :-1, :], (0, 0, 0, 1))
        gx = F.pad(u[..., :, 1:] - u[..., :, :-1], (0, 1, 0, 0))
        return 0.5 * (u - noisy).square().sum() + 0.08 * (gx.square() + gy.square()).sqrt().sum()
    assert energy(denoised) < energy(noisy)
    for transform in (light_purify, heavy_purify):
        a, _ = transform(x, torch.Generator(device=device).manual_seed(SEED))
        b, _ = transform(x, torch.Generator(device=device).manual_seed(SEED))
        assert a.shape == x.shape and torch.equal(a, b) and torch.isfinite(a).all()
        assert a.min() >= -1 and a.max() <= 1
    scores = torch.tensor([[1., 0.], [0., 1.]])
    metrics = ref.compute_metrics_from_features(
        {m: scores for m in ref.MODEL_ORDER}, {m: scores for m in ref.MODEL_ORDER},
        {m: scores[:1] for m in ref.MODEL_ORDER}, ["a", "b"], "IR152")
    assert metrics["models"]["IR152"]["dsr_pct"]["far_0.01"] == 0
    assert metrics["models"]["IR152"]["isr_pct"]["far_0.01"] == 50
    print("[Self-test] range, seed, TV energy, chroma and metric checks passed", flush=True)


@torch.no_grad()
def generate(adv_pils, stems, device, ref, timesteps=None):
    timings, draws = {}, {}
    original = timesteps is None
    timesteps = (150, 250) if original else timesteps
    sd_names = NAMES[2:] if original else [f"Cand_1Step_UNet_t{t}" for t in timesteps]
    for name, transform in zip(NAMES[:2] if original else (), (light_purify, heavy_purify)):
        start = time.perf_counter()
        draws[name] = []
        for idx, (pil, stem) in enumerate(zip(adv_pils, stems)):
            x = ref.pil_to_neg1_1_tensor(pil).unsqueeze(0).to(device)
            out, params = transform(x, torch.Generator(device=device).manual_seed(SEED + idx))
            save_output(out, name, stem)
            draws[name].append({"id": stem, **params})
        torch.cuda.synchronize()
        timings[name] = time.perf_counter() - start
        print(f"[Generated] {name}: {len(stems)} images, {timings[name]:.1f}s", flush=True)
        del x, out
    free_cuda()

    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    sd = REPO / "pretrained/stable-diffusion-v1-5"
    tokenizer = CLIPTokenizer.from_pretrained(sd, subfolder="tokenizer", local_files_only=True)
    text_encoder = CLIPTextModel.from_pretrained(
        sd, subfolder="text_encoder", torch_dtype=torch.float16, local_files_only=True).eval().to(device)
    tokens = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length,
                       truncation=True, return_tensors="pt").input_ids.to(device)
    embedding = text_encoder(tokens)[0]
    del text_encoder, tokenizer, tokens
    free_cuda()
    vae = AutoencoderKL.from_pretrained(
        sd, subfolder="vae", torch_dtype=torch.float16, local_files_only=True).eval().to(device)
    vae.requires_grad_(False)
    vae.enable_slicing()
    unet = UNet2DConditionModel.from_pretrained(
        sd, subfolder="unet", torch_dtype=torch.float16, local_files_only=True).eval().to(device)
    unet.requires_grad_(False)
    unet.set_attention_slice("auto")
    scheduler = DDPMScheduler.from_pretrained(sd, subfolder="scheduler", local_files_only=True)
    assert scheduler.config.prediction_type == "epsilon"
    scaling = vae.config.scaling_factor
    timings.update({name: 0.0 for name in sd_names})
    for idx, (pil, stem) in enumerate(zip(adv_pils, stems)):
        gen = torch.Generator(device=device).manual_seed(SEED + idx)
        x = ref.pil_to_neg1_1_tensor(pil).unsqueeze(0).to(device, dtype=torch.float16)
        torch.cuda.synchronize()
        start = time.perf_counter()
        z0 = vae.encode(x).latent_dist.sample(generator=gen) * scaling
        torch.cuda.synchronize()
        encode_time = time.perf_counter() - start
        if original:
            start = time.perf_counter()
            save_output(vae.decode(z0 / scaling).sample.clamp(-1, 1), NAMES[2], stem)
            torch.cuda.synchronize()
            timings[NAMES[2]] += encode_time + time.perf_counter() - start
        noise = torch.randn(z0.shape, generator=gen, device=device, dtype=z0.dtype)
        for timestep, name in zip(timesteps, sd_names[1:] if original else sd_names):
            start = time.perf_counter()
            t = torch.tensor([timestep], device=device, dtype=torch.long)
            zt = scheduler.add_noise(z0, noise, t)
            eps = unet(zt, t, encoder_hidden_states=embedding).sample
            alpha = scheduler.alphas_cumprod[timestep].to(device=device, dtype=torch.float32)
            # Compute x0 in fp32 to avoid extra cancellation in the one-step inversion.
            predicted = (zt.float() - (1 - alpha).sqrt() * eps.float()) / alpha.sqrt()
            save_output(vae.decode(predicted.to(z0.dtype) / scaling).sample.clamp(-1, 1), name, stem)
            torch.cuda.synchronize()
            timings[name] += encode_time + time.perf_counter() - start
        if (idx + 1) % 10 == 0 or idx + 1 == len(stems):
            print(f"[SD components] {idx + 1}/{len(stems)}; allocated "
                  f"{torch.cuda.memory_allocated()/2**20:.0f} MiB", flush=True)
    del vae, unet, embedding, scheduler, x, z0, noise, zt, eps, predicted, alpha, t
    free_cuda()
    return timings, draws


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def historical_rows():
    text = (ROOT / "research_docs/pre_robustness_report.md").read_text(encoding="utf-8-sig")
    table = text.split("### 4.3", 1)[1]
    rows = []
    for line in table.splitlines():
        if line.startswith("| 无处理") or line.startswith("| SD v1.5 Img2Img"):
            cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
            cells[0] += "（历史）"
            rows.append("| " + " | ".join(cells[:6]) + " |")
    assert len(rows) == 4
    return rows


def triplet(model, far):
    return " / ".join(f"{model[key][far]:.2f}%" for key in
                      ("isr_pct", "dsr_pct", "both_isr_dsr_pct"))


def write_report(results, meta, records):
    lines = ["# R1 本地 8G 代理探针报告", "",
        f"- 时间：{meta['evaluated_at']}；N=76，00000–00075，目标 085807.jpg；seed=42，逐图 seed=42+idx。",
        "- 输入：DiffAIM/result_IR152 的原有 PNG；源/目标 JPG 沿用原评测脚本中心裁剪、PIL 默认缩放至 512×512。",
        "- 全程 torch.no_grad()；SD 组件 fp16，FR fp32；SD 全部释放后才加载 4 个 FR，batch_size=8。",
        f"- GPU：{meta['gpu']}；峰值 allocated={meta['peak_allocated_mib']:.1f} MiB，reserved={meta['peak_reserved_mib']:.1f} MiB。",
        "- ISR：cos(tgt)>τ；DSR：cos(src)≤τ；双达标：同一张图同时满足二者。历史行直接引自 pre_robustness_report.md §4.3，未重跑 SD Img2Img。", "",
        "## 留出黑盒 IR152 汇总", "",
        "| 处理 | cos(x′,tgt) | cos(x′,src) | FAR=0.01：ISR / DSR / 双达标 | FAR=0.1：ISR / DSR / 双达标 | PSNR / SSIM vs src |",
        "| :--- | ---: | ---: | :---: | :---: | :---: |"]
    old = historical_rows()
    lines.append(old[0])
    for name, result in results.items():
        m, q = result["models"]["IR152"], result["quality_vs_src"]
        lines.append(f"| {name} | {m['mean_cos_tgt']:.4f} | {m['mean_cos_src']:.4f} | "
                     f"{triplet(m, 'far_0.01')} | {triplet(m, 'far_0.1')} | "
                     f"{q['mean_psnr_db']:.2f} dB / {q['mean_ssim']:.4f} |")
    lines.extend(old[1:])
    lines += ["", "No Defense（本次重算）用于检查历史口径；五个候选均采用同样的最终 RGB uint8 四舍五入、无损 PNG 输出，再送入 FR 与画质评测。", "",
              "## 与本次 No Defense 的配对变化", "",
              "Δcos(src)>0 且 ΔDSR<0 表示源身份回弹。区间为按图配对 bootstrap 95% CI（10,000 次，seed=42），只描述本批单目标样本的不确定性。", "",
              "| 候选 | Δcos(src) [95% CI] | ΔDSR FAR=0.01，百分点 [95% CI] | ΔDSR FAR=0.1，百分点 [95% CI] | 源回弹幅度 / 历史 SD s=0.15 幅度 |",
              "| :--- | :---: | :---: | :---: | ---: |"]
    baseline = [r for r in records if r["condition"] == "No Defense (recomputed)" and r["model"] == "IR152"]
    base = np.array([r["cos_src"] for r in baseline])
    boot = np.random.default_rng(SEED).integers(0, 76, (10000, 76))
    for name in NAMES:
        values = np.array([r["cos_src"] for r in records if r["condition"] == name and r["model"] == "IR152"])
        deltas = [values - base, ((values <= 0.166788).astype(float) - (base <= 0.166788)) * 100,
                  ((values <= 0.094632).astype(float) - (base <= 0.094632)) * 100]
        cells = []
        for delta, precision in zip(deltas, (4, 2, 2)):
            lo, hi = np.quantile(delta[boot].mean(1), (0.025, 0.975))
            cells.append(f"{delta.mean():+.{precision}f} [{lo:+.{precision}f}, {hi:+.{precision}f}]")
        lines.append(f"| {name} | {' | '.join(cells)} | {deltas[0].mean()/(0.1624-0.0679):.1%} |")
    lines += ["", "## 算子与执行细节", "",
        "- T2：[-1,1] 中双线性→128；σ∈U[0.04,0.08] 加噪并 clamp；7×7 RGB 联合双边核，σd=2.0、σr=0.15、reflect 边界；双三次→512 并 clamp。",
        "- T3：双线性→r∈{64,96}；σ∈U[0.10,0.16] 加噪并 clamp；双三次→128；各 RGB 通道 5 次 Chambolle 对偶更新（τ=0.25、λ=0.08、零通量边界）；[0,1] 全范围 YCbCr 中 Cb/Cr 5×5 高斯（σ=1.0、reflect），转 RGB；双三次→512 并 clamp。",
        "- 原公式未指定 T3 首次缩放插值、高斯色度 σ 与双边颜色距离：此处分别固定为双线性、1.0 与 RGB 欧氏距离；没有调参。所有插值 align_corners=False，不额外启用 antialias。",
        "- 三个扩散候选共用每图 VAE 后验采样 z0=0.18215·encode(x).latent_dist.sample(seed=42+idx)；t150/t250 共用随后采样的 ε。",
        "- DDPM 使用本地 SD v1.5 scheduler 配置：1000 步、scaled_linear β=[0.00085,0.012]、epsilon prediction；zt=√ᾱt·z0+√(1−ᾱt)·ε；x̂0=(zt−√(1−ᾱt)·UNet(zt,t,empty_prompt))/√ᾱt，再除 scaling_factor 解码。空提示，无 CFG（相当于 guidance_scale=1）。没有多步 scheduler.step 或潜码裁剪。",
        "- 单步候选以 fp16 运行 VAE/UNet；还原 x̂0 的标量公式在 fp32 计算，再转回 fp16 解码。T2/T3 为 fp32，输出全部严格 [1,3,512,512]、[-1,1]。",
        "- FR 使用 AdaptiveAvgPool2d：FaceNet 160×160，其他 112×112；PSNR/SSIM 完全复用旧脚本（RGB、σ=1.5 的 Wang SSIM、边缘裁 5）。",
        "- 此探针检验已有保护图经代理后的前向响应；不能据此证明用代理优化后的图像能抵御真实净化，也未检验 BPDA/真实梯度、DiffPure、FacePurifier 或跨身份泛化。", "",
        "## 四个 FR 模型的完整结果", "",
        "| 条件 | 模型 | cos(tgt) | cos(src) | FAR=0.01：ISR / DSR / 双达标 | FAR=0.1：ISR / DSR / 双达标 |",
        "| :--- | :--- | ---: | ---: | :---: | :---: |"]
    for name, result in results.items():
        for model, m in result["models"].items():
            lines.append(f"| {name} | {model} | {m['mean_cos_tgt']:.4f} | {m['mean_cos_src']:.4f} | "
                         f"{triplet(m, 'far_0.01')} | {triplet(m, 'far_0.1')} |")
    lines += ["", "## 复现与原始数据", "",
        "```powershell", "& 'D:/conda_envs/dl_study/python.exe' -X utf8 'D:/idea/eval_r1_proxy_probe.py'", "```", "",
        "- 自检：同一命令加 --self-test（不生成实验图或报告）。",
        "- 逐图全精度 cos/PSNR/SSIM：ccfa-workfiles/experiments/r1-proxy-probe/per_image.csv。",
        "- 汇总、阈值、随机参数、输入 SHA256、阶段耗时与环境：同目录 results.json。",
        "- 五组处理图：同目录 images/<候选>/00000.png–00075.png。",
        f"- 参考评测脚本：{meta['reference_script']}。所有输入与 DiffAIM 源码保持不变。", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def append_light_report(results, meta, prior):
    lines = ["", "## 单步 UNet 轻时间步补测（t=50/75/100/125）", "",
        f"- 时间：{meta['evaluated_at']}；N=76；seed=42，逐图 42+idx；四个 FR、阈值和输入 SHA256 与原探针一致。",
        "- 只生成并评测四个新时间步。T2/T3、VAE 往返、t150/t250 和 SD Img2Img 均未重跑。",
        "- 每图仍先以同一 CUDA generator 采样 VAE 后验潜码，再采样共享噪声；VAE/UNet fp16，空提示、无 CFG，x̂0 公式及 RGB uint8 输出与原探针一致。",
        "- 全程 torch.no_grad()；SD 全部释放后加载四个 fp32 FR；batch_size=8。",
        f"- 峰值 allocated={meta['peak_allocated_mib']:.1f} MiB，reserved={meta['peak_reserved_mib']:.1f} MiB；耗时 {meta['total_seconds']:.1f} 秒。", "",
        "### IR152 对照表", "",
        "| 处理 | cos(x′,tgt) | cos(x′,src) | FAR=0.01：ISR / DSR / 双达标 | FAR=0.1：ISR / DSR / 双达标 | PSNR / SSIM vs src |",
        "| :--- | ---: | ---: | :---: | :---: | :---: |"]
    compared = {**results, "Cand_1Step_UNet_t150（既有，未重跑）": prior['results']['Cand_1Step_UNet_t150']}
    for name, result in compared.items():
        m, q = result['models']['IR152'], result['quality_vs_src']
        lines.append(f"| {name} | {m['mean_cos_tgt']:.4f} | {m['mean_cos_src']:.4f} | "
                     f"{triplet(m, 'far_0.01')} | {triplet(m, 'far_0.1')} | "
                     f"{q['mean_psnr_db']:.2f} dB / {q['mean_ssim']:.4f} |")
    lines.extend(historical_rows()[1:])
    lines += ["", "### 四个 FR 模型的补测结果", "",
        "| 条件 | 模型 | cos(tgt) | cos(src) | FAR=0.01：ISR / DSR / 双达标 | FAR=0.1：ISR / DSR / 双达标 |",
        "| :--- | :--- | ---: | ---: | :---: | :---: |"]
    for name, result in results.items():
        for model, m in result['models'].items():
            lines.append(f"| {name} | {model} | {m['mean_cos_tgt']:.4f} | {m['mean_cos_src']:.4f} | "
                         f"{triplet(m, 'far_0.01')} | {triplet(m, 'far_0.1')} |")
    lines += ["", "补测原始记录位于 ccfa-workfiles/experiments/r1-proxy-probe/：results_light_timesteps.json、per_image_light_timesteps.csv；处理图位于 images/Cand_1Step_UNet_t<时间步>/。原始 results.json、per_image.csv 和旧处理图保持不变。", "",
        "```powershell", "& 'D:/conda_envs/dl_study/python.exe' -X utf8 'D:/idea/eval_r1_proxy_probe.py' --light-timesteps", "```", ""]
    with REPORT.open("a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-script", type=Path,
                        default=Path(r"D:\科研\experiments\diffaim_repro_eval\eval_pre_robustness.py"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--light-timesteps", action="store_true",
                      help="Only run t=50/75/100/125; preserve prior results and append the report.")
    args = parser.parse_args()
    ref = load_reference(args.reference_script)
    if not torch.cuda.is_available():
        raise RuntimeError("This fp16 8 GB probe requires the local CUDA environment.")
    device = torch.device("cuda:0")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    if not args.light_timesteps:
        self_test(device, ref)
    if args.self_test:
        return
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    stems = [f"{i:05d}" for i in range(76)]
    def resolve_image(directory, stem):
        matches = [p for p in directory.glob(stem + ".*") if p.suffix.lower() in ref.IMAGE_EXTS]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one image for {stem} in {directory}: {matches}")
        return matches[0]
    adv_paths = [resolve_image(REPO / "result_IR152", stem) for stem in stems]
    src_paths = [resolve_image(REPO / "dataset_celeba100/src", stem) for stem in stems]
    target = REPO / "dataset_celeba100/target/085807.jpg"
    if args.light_timesteps:
        prior = json.loads((WORK / "results.json").read_text(encoding="utf-8"))
        assert REPORT.is_file(), "Original report required before appending"
        assert ref.FR_THRESHOLDS == prior['meta']['thresholds'], "FR thresholds changed"
        assert sha256(args.reference_script) == prior['meta']['reference_script_sha256'], "Reference script changed"
        for path in [*adv_paths, *src_paths, target]:
            assert sha256(path) == prior['meta']['sha256'][str(path.relative_to(ROOT))], path
    timesteps = (50, 75, 100, 125) if args.light_timesteps else None
    names = [f"Cand_1Step_UNet_t{t}" for t in timesteps] if args.light_timesteps else NAMES
    for path in adv_paths:
        with Image.open(path) as im:
            assert im.size == (512, 512), (path, im.size)
    adv_pils = [ref.load_square_pil(p) for p in adv_paths]
    src_pils = [ref.load_square_pil(p) for p in src_paths]
    tgt_pil = ref.load_square_pil(target)
    for name in names:
        (WORK / "images" / name).mkdir(parents=True, exist_ok=True)
    timings, draws = generate(adv_pils, stems, device, ref, timesteps)
    assert torch.cuda.memory_allocated() < 16 * 2**20, "SD tensors still resident before FR phase"
    models, pools = ref.load_fr_models(REPO, REPO / "pretrained", device)
    def features(pils):
        return ref.extract_features_batched([ref.pil_to_neg1_1_tensor(p) for p in pils],
                                            models, pools, device, batch_size=8)
    src_features, tgt_features = features(src_pils), features([tgt_pil])
    results, records = {}, []
    for name in names if args.light_timesteps else ["No Defense (recomputed)", *names]:
        pils = adv_pils if name.startswith("No Defense") else [
            ref.load_square_pil(WORK / "images" / name / f"{stem}.png") for stem in stems]
        feats = features(pils)
        result = ref.compute_metrics_from_features(feats, src_features, tgt_features, stems, "IR152")
        quality = [(ref.compute_psnr(np.asarray(p), np.asarray(s)), ref.compute_ssim(np.asarray(p), np.asarray(s)))
                   for p, s in zip(pils, src_pils)]
        result["quality_vs_src"] = {"mean_psnr_db": float(np.mean([q[0] for q in quality])),
                                     "mean_ssim": float(np.mean([q[1] for q in quality]))}
        results[name] = result
        for model in ref.MODEL_ORDER:
            cos_src = F.cosine_similarity(feats[model], src_features[model]).numpy()
            cos_tgt = F.cosine_similarity(feats[model], tgt_features[model].expand_as(feats[model])).numpy()
            for idx, stem in enumerate(stems):
                records.append({"condition": name, "id": stem, "model": model,
                                "cos_tgt": float(cos_tgt[idx]), "cos_src": float(cos_src[idx]),
                                "psnr_vs_src_db": quality[idx][0], "ssim_vs_src": quality[idx][1]})
        m = result["models"]["IR152"]
        print(f"[Evaluated] {name}: IR152 tgt/src={m['mean_cos_tgt']:.4f}/{m['mean_cos_src']:.4f}; "
              f"FAR .01 {triplet(m, 'far_0.01')}", flush=True)
    baseline = (prior if args.light_timesteps else {'results': results})['results']["No Defense (recomputed)"]["models"]["IR152"]
    # Fail visibly if the historical comparator is a different batch or preprocessing.
    assert abs(baseline["mean_cos_tgt"] - 0.3105) <= 0.0001, baseline
    assert abs(baseline["mean_cos_src"] - 0.0679) <= 0.0001, baseline
    assert baseline["dsr_pct"]["far_0.01"] == 80.26, baseline
    meta = {"evaluated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
            "reference_script": str(args.reference_script.resolve()), "seed": SEED,
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "python": sys.version, "num_images": 76, "thresholds": ref.FR_THRESHOLDS,
            "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
            "transform_seconds": timings, "total_seconds": time.perf_counter() - started,
            "sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [*adv_paths, *src_paths, target, Path(__file__)]},
            "reference_script_sha256": sha256(args.reference_script)}
    suffix = "_light_timesteps" if args.light_timesteps else ""
    if args.light_timesteps:
        meta.update({'timesteps': list(timesteps), 'prior_results_sha256': sha256(WORK / 'results.json')})
    with (WORK / f"per_image{suffix}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (WORK / f"results{suffix}.json").write_text(json.dumps({"meta": meta, "draws": draws, "results": results},
                                                  ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if args.light_timesteps:
        append_light_report(results, meta, prior)
    else:
        write_report(results, meta, records)
    print(f"[Saved] {REPORT}; peak {meta['peak_allocated_mib']:.1f} MiB; "
          f"elapsed {meta['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
