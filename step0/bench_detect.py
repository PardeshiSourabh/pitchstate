"""How many image tiles per second can the detector process on this card?
Plain PyTorch fp16, no TensorRT, so this is a floor. Timing does not depend on image content."""
import time, json, sys, torch, rfdetr, warnings
warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True
out = []
for name in ["RFDETRNano", "RFDETRSmall", "RFDETRMedium"]:
    m = getattr(rfdetr, name)(); res = m.model_config.resolution
    net = m.model.model.cuda().eval()
    n = sum(p.numel() for p in net.parameters()) / 1e6
    for bs in (1, 4, 8, 16):
        x = torch.randn(bs, 3, res, res, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            for _ in range(8): net(x)
            torch.cuda.synchronize(); ts = []
            t_end = time.perf_counter() + 2
            while time.perf_counter() < t_end:
                t = time.perf_counter(); net(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        ts.sort()
        r = dict(model=name, px=res, params_m=round(n,1), batch=bs, runs=len(ts), median_ms=round(ts[len(ts)//2]*1e3,1),
                 p95_ms=round(ts[int(len(ts)*.95)]*1e3,1), tiles_per_s=round(bs/ts[len(ts)//2]),
                 vram_gb=round(torch.cuda.max_memory_allocated()/1e9,2))
        out.append(r); print(r, flush=True)
    del m, net; torch.cuda.empty_cache()
json.dump(out, open("bench_detect.json", "w"), indent=1)
