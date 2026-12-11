"""Seven-group CelebA-HQ pixel DDPM probe, independent of DiffPure source."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import UNet2DModel, DDPMScheduler
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "research_docs/2026-12-11_diffpure_30img_probe"
REVISION = "4cb6117472e6e4f45c5afe606b101858c27c3802"
MODEL_SHA = "3ec1b462abd49605d4f7cddfe453626e9aea1edc8c2449450a1c054efb863abf"
STEMS = [f"{i:05d}" for i in range(30)]
THRESHOLDS = {"far_0.01": 0.166788, "far_0.1": 0.094632}
GROUPS = {"DiffAIM": ROOT/"DiffAIM/result_IR152", "SaddleGame": ROOT/"DiffAIM/IR152",
          **{name: ROOT/"results_30"/name/"IR152" for name in ("pure_t1","pure_t2","pure_t3","pure_t4","static_all")}}

def write_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def bindings():
    manifest = {}
    for name, directory in GROUPS.items():
        paths = [directory/f"{stem}.png" for stem in STEMS]
        for path in paths:
            with Image.open(path) as image:
                assert image.format == "PNG" and image.size == (512,512), str(path)
                image.load()
        manifest[name] = dict(path=str(directory.resolve()), selected_count=30,
                              total_png=len(list(directory.glob("*.png"))), files={p.name:sha(p) for p in paths})
        print(f"{name}: {directory.resolve()} | verified 30 selected PNGs 512x512 | total={manifest[name]['total_png']}",flush=True)
    return manifest

def tensor(path, device):
    with Image.open(path) as image:
        image = image.convert("RGB")
        w,h = image.size
        if w!=h:
            side=min(w,h)
            left,top=(w-side)//2,(h-side)//2
            image=image.crop((left,top,left+side,top+side))
        if image.size!=(512,512):
            image=image.resize((512,512))
        array=np.asarray(image,dtype=np.float32).copy()
    return (torch.from_numpy(array).permute(2,0,1).unsqueeze(0).to(device)/127.5-1)

def ssim(a,b):
    scores=[]
    for i in range(3):
        x,y=a[:,:,i],b[:,:,i]
        mx=gaussian_filter(x,1.5,truncate=3.5)
        my=gaussian_filter(y,1.5,truncate=3.5)
        vx=gaussian_filter(x*x,1.5,truncate=3.5)-mx*mx
        vy=gaussian_filter(y*y,1.5,truncate=3.5)-my*my
        cov=gaussian_filter(x*y,1.5,truncate=3.5)-mx*my
        score=((2*mx*my+(.01*255)**2)*(2*cov+(.03*255)**2))/((mx*mx+my*my+(.01*255)**2)*(vx+vy+(.03*255)**2))
        scores.append(float(score[5:-5,5:-5].mean()))
    return sum(scores)/3

def quality(candidate,source):
    # Preserve float32 purifier output for FR, use continuous [0,255] values for quality.
    a=((candidate[0].permute(1,2,0).cpu().double().numpy()+1)*127.5)
    b=((source[0].permute(1,2,0).cpu().double().numpy()+1)*127.5)
    mse=float(np.mean((a-b)**2))
    if mse<=0: raise RuntimeError("Unexpected exact reconstruction")
    return 10*math.log10(255**2/mse),ssim(a,b)

def make_scheduler(model_dir):
    # Match DiffPure's np.float64 beta construction then FP32 tensor conversion.
    betas=np.linspace(.0001,.02,1000,dtype=np.float64)
    scheduler=DDPMScheduler.from_pretrained(str(model_dir),local_files_only=True,
        clip_sample=False,variance_type="fixed_small",prediction_type="epsilon",trained_betas=betas)
    scheduler.set_timesteps(1000)
    assert not scheduler.config.clip_sample and scheduler.config.variance_type=="fixed_small"
    assert scheduler.config.prediction_type=="epsilon"
    assert torch.equal(scheduler.betas,torch.from_numpy(betas).float())
    return scheduler

def check_scheduler(scheduler):
    # Compare epsilon-form posterior mean against original DiffPure's formula.
    torch.manual_seed(42)
    x=torch.randn(1,3,8,8)
    eps=torch.randn_like(x)
    errors=[]
    alphas=1-scheduler.betas
    abar=alphas.cumprod(0)
    prev=torch.cat([torch.ones(1),abar[:-1]])
    posterior=scheduler.betas*(1-prev)/(1-abar)
    for t in (0,49,99,149):
        mean=(x-scheduler.betas[t]/(1-abar[t]).sqrt()*eps)/alphas[t].sqrt()
        gen=torch.Generator().manual_seed(57)
        result=scheduler.step(eps,t,x,generator=gen).prev_sample
        noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(57))
        expected=mean+(posterior[t].clamp(min=1e-20).sqrt()*noise if t>0 else 0)
        error=float((result-expected).abs().max())
        torch.testing.assert_close(result,expected,atol=2e-4,rtol=2e-4)
        errors.append(dict(t=t,max_abs_error=error))
    return errors

@torch.no_grad()
def purify(model,scheduler,image,steps,index):
    x=F.interpolate(image,size=(256,256),mode="bilinear",align_corners=False)
    gen=torch.Generator(device=image.device).manual_seed(42+index)
    noise=torch.randn(x.shape,dtype=torch.float32,device=image.device,generator=gen)
    x=scheduler.add_noise(x,noise,torch.tensor([steps-1],device=image.device))
    for t in range(steps-1,-1,-1):
        noise_prediction=model(x,t).sample
        x=scheduler.step(noise_prediction,t,x,generator=gen).prev_sample
    return F.interpolate(x,size=(512,512),mode="bilinear",align_corners=False).clamp(-1,1)

def export(rows,meta):
    fields=["group","t_star","id","cos_tgt","cos_src","psnr_db","ssim"]
    with (OUT/"per_image_IR152.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary=[]
    for group in GROUPS:
        for steps in (50,100,150):
            block=[r for r in rows if r["group"]==group and r["t_star"]==steps]
            assert len(block)==30
            for far,tau in THRESHOLDS.items():
                flags=[(r["cos_tgt"]>tau,r["cos_src"]<=tau) for r in block]
                counts=[sum(a for a,b in flags),sum(b for a,b in flags),sum(a and b for a,b in flags)]
                summary.append(dict(group=group,t_star=steps,far=far,threshold=tau,
                    isr_count=counts[0],dsr_count=counts[1],dual_count=counts[2],
                    isr_pct=counts[0]*100/30,dsr_pct=counts[1]*100/30,dual_pct=counts[2]*100/30,
                    **{f"mean_{key}":sum(r[key] for r in block)/30 for key in ("cos_tgt","cos_src","psnr_db","ssim")}))
    with (OUT/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_json(OUT/"results.json",dict(meta=meta,summary=summary,per_image=rows))
    lines=["# 七组 30 图 CelebA-HQ 像素 DDPM 净化探针","",
        "使用 google/ddpm-ema-celebahq-256，diffusers UNet2DModel，FP32、batch size 1。每档对每张图重新设置 CUDA Generator 种子 42+idx。输入缩放至 256×256，前向加噪索引为 t_star−1，逆扩散从 t_star−1 到 0，共 t_star 步，输出双线性缩放至 512×512 后裁剪至 [-1,1]。",
        "",
        "DDPMScheduler 显式设置 clip_sample=False、variance_type=fixed_small、prediction_type=epsilon。线性 beta 从 0.0001 到 0.02，共 1000 步，按 DiffPure 的 NumPy FP64 创建后转为 FP32。后验公式校验误差与版本保存在 results.json。",
        "",
        "该实现对齐 DiffPure CelebA-HQ DDPM 的采样方程。模型使用用户指定的 Google 转换权重，本次未将其参数逐项映射至 NVIDIA 原始 checkpoint 做比对，因此未验证两套权重逐元素一致。FP32 运算次序导致微小数值差异，方程检查采用数值容差。",
        "",
        "IR152 使用 FP32。FAR=0.01 阈值 0.166788，FAR=0.1 阈值 0.094632。PSNR/SSIM 相对配对源图计算，质量统计直接使用连续 [0,255] 浮点输出，无 PNG 量化。净化输出用于 FR 时保持 FP32 [-1,1]。SSIM 沿用前轮高斯窗口和边界裁切口径。",
        "",
        "源图 00000–00029，目标图 085807.jpg。原版 76 张目录严格仅切片前 30 张。完整绑定路径、所选文件 SHA-256、运行耗时和精度见 results.json。",""]
    for far in THRESHOLDS:
        lines += [f"## IR152 @ {far}","","| 策略 | t_star | ISR | DSR | 双达标 | 平均 cos_tgt | 平均 cos_src | PSNR/dB | SSIM |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in summary:
            if r["far"]!=far: continue
            metrics=[f"{r[k+'_pct']:.2f}%（{r[k+'_count']}/30）" for k in ("isr","dsr","dual")]
            lines.append("| "+" | ".join([r["group"],str(r["t_star"]),*metrics,
                f"{r['mean_cos_tgt']:.6f}",f"{r['mean_cos_src']:.6f}",f"{r['mean_psnr_db']:.4f}",f"{r['mean_ssim']:.4f}"])+" |")
        lines.append("")
    lines += ["## 复现来源","",
      "- https://github.com/NVlabs/DiffPure/blob/master/runners/diffpure_ddpm.py",
      "- https://github.com/NVlabs/DiffPure/blob/master/configs/celeba.yml",
      f"- https://huggingface.co/google/ddpm-ema-celebahq-256/tree/{REVISION}",""]
    (OUT/"报告.md").write_text("\n".join(lines),encoding="utf-8")

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model-dir",type=Path,default=Path("/hy-tmp/.diffaim-setup/ddpm-celebahq"))
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    manifest=bindings()
    if args.check_only: return
    assert sha(args.model_dir/"diffusion_pytorch_model.bin")==MODEL_SHA
    OUT.mkdir(exist_ok=True)
    assert not any(OUT.iterdir()), "Output directory contains previous results"
    start=time.monotonic()
    device=torch.device("cuda:0")
    scheduler=make_scheduler(args.model_dir)
    errors=check_scheduler(scheduler)
    spec=importlib.util.spec_from_file_location("attack_utils",ROOT/"DiffAIM/utils/attack_utils.py")
    sys.path.insert(0,str(ROOT/"DiffAIM"))
    attack=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(attack)
    from models.ir152 import IR_152
    fr=IR_152([112,112])
    fr.load_state_dict(torch.load(ROOT/"DiffAIM/pretrained/ir152.pth",map_location="cpu",weights_only=True))
    fr=fr.float().eval().to(device)
    fr.requires_grad_(False)
    model=UNet2DModel.from_pretrained(str(args.model_dir),local_files_only=True,torch_dtype=torch.float32).to(device).eval()
    assert next(fr.parameters()).dtype==next(model.parameters()).dtype==torch.float32
    source_paths=[ROOT/"DiffAIM/dataset_celeba100/src"/f"{stem}.jpg" for stem in STEMS]
    target_path=ROOT/"DiffAIM/dataset_celeba100/target/085807.jpg"
    def embedding(x):
        return F.normalize(fr(F.adaptive_avg_pool2d(x,(112,112))),dim=1)
    sources=[tensor(p,device) for p in source_paths]
    source_features=[embedding(x) for x in sources]
    target_feature=embedding(tensor(target_path,device))
    rows=[]
    for group,directory in GROUPS.items():
        for steps in (50,100,150):
            for index,stem in enumerate(STEMS):
                clean=tensor(directory/f"{stem}.png",device)
                purified=purify(model,scheduler,clean,steps,index)
                features=embedding(purified)
                psnr,score=quality(purified,sources[index])
                row=dict(group=group,t_star=steps,id=stem,
                         cos_tgt=float((features*target_feature).sum()),
                         cos_src=float((features*source_features[index]).sum()),
                         psnr_db=psnr,ssim=score)
                assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
                rows.append(row)
                write_json(OUT/"progress.json",dict(completed=len(rows),total=630,last=row))
                if (index+1)%5==0: print(f"{group} t_star={steps} {index+1}/30, total={len(rows)}/630",flush=True)
    torch.cuda.synchronize()
    meta=dict(model="google/ddpm-ema-celebahq-256",revision=REVISION,model_sha256=MODEL_SHA,
              bindings=manifest,source_sha256={p.name:sha(p) for p in source_paths},target_sha256=sha(target_path),
              torch_version=torch.__version__,unet_dtype=str(next(model.parameters()).dtype),
              fr_dtype=str(next(fr.parameters()).dtype),posterior_formula_checks=errors,
              scheduler=json.loads(json.dumps(dict(scheduler.config),default=lambda value:value.tolist() if isinstance(value,np.ndarray) else str(value))),elapsed_seconds=time.monotonic()-start,
              cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    assert len(rows)==630
    export(rows,meta)
    print(f"Complete: 630 records, {meta['elapsed_seconds']:.1f} seconds",flush=True)

if __name__=="__main__":
    main()

