#!/usr/bin/env python3
import argparse, subprocess, re, json, sys, shutil
MODEL_LIMITS={
 "nemotron_e4b":{"min_vram_gb":7,"min_ram_gb":12,"description":"E4B Q4_K_M (~4GB GGUF)"},
 "saluki_27b_iq2":{"min_vram_gb":12,"min_ram_gb":20,"description":"Saluki 27B IQ2-mix (~7.9GB GGUF)"},
 "qwen_27b_q5":{"min_vram_gb":24,"min_ram_gb":32,"description":"Qwen 27B Q5_K_M plus runtime/cache"},
 "flint_40b_iq3":{"min_vram_gb":22,"min_ram_gb":32,"description":"Flint 40B IQ3_S (~16.5GB plus runtime/cache)"},
 "flint_40b_abl_q4":{"min_vram_gb":30,"min_ram_gb":40,"description":"Flint abliterated Q4_K_M (~24GB plus runtime/cache)"},
 "nemotron_74b_a9b":{"min_vram_gb":32,"min_ram_gb":48,"description":"Nemotron 74B-A9B 24GB quant plus runtime/cache"}
}
def memory_gb():
    try:
        out=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free","--format=csv,noheader,nounits"],text=True)
        gpu=[]
        for line in out.strip().splitlines():
            name,total,free=[x.strip() for x in line.split(",")]
            gpu.append({"name":name,"total_gb":int(total)/1024,"free_gb":int(free)/1024})
    except Exception as e:gpu=[]
    try:
        with open("/proc/meminfo") as f:
            total=int(re.search(r"MemTotal:\s+(\d+)",f.read()).group(1))/1024/1024
    except Exception:total=0
    return gpu,total
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True,choices=MODEL_LIMITS);p.add_argument("--platform",default="unknown");p.add_argument("--allow-unsafe",action="store_true")
    a=p.parse_args();gpus,ram=memory_gb();cfg=MODEL_LIMITS[a.model];aggregate=sum(g["total_gb"] for g in gpus);free=sum(g["free_gb"] for g in gpus)
    print(f"Platform: {a.platform}\nModel: {cfg['description']}\nDetected GPU(s): {gpus or 'NONE'}\nAggregate VRAM: {aggregate:.1f} GB total, {free:.1f} GB free\nSystem RAM: {ram:.1f} GB\nRequired: >= {cfg['min_vram_gb']} GB aggregate GPU VRAM and >= {cfg['min_ram_gb']} GB RAM")
    if not gpus: print("\nBLOCKED: No CUDA GPU detected. Enable GPU accelerator.");sys.exit(20)
    failures=[]
    if aggregate<cfg["min_vram_gb"]:failures.append(f"GPU memory {aggregate:.1f} GB < required {cfg['min_vram_gb']} GB")
    if free<cfg["min_vram_gb"]*0.8:failures.append(f"currently free GPU memory {free:.1f} GB is below 80% of minimum")
    if ram<cfg["min_ram_gb"]:failures.append(f"system RAM {ram:.1f} GB < required {cfg['min_ram_gb']} GB")
    if failures:
        print("\nDOWNLOAD BLOCKED — model download will not be started:")
        for x in failures:print(" - "+x)
        print("\nUse a higher-memory GPU, close other GPU workloads, or choose a smaller benchmark model.")
        if not a.allow_unsafe:sys.exit(21)
        print("WARNING: --allow-unsafe supplied; continuing against guard recommendation.")
    print("\nGPU CHECK PASSED. Download permitted.")
if __name__=="__main__":main()
