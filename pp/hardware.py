import os, platform, shutil, subprocess

def profile():
    """Best-effort hardware profile: CPU count, RAM, NVIDIA GPU VRAM (if any)."""
    info = {"os": platform.system(), "cpu_count": os.cpu_count(), "ram_total_mb": None,
            "ram_free_mb": None, "gpu": None, "vram_total_mb": None}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["ram_total_mb"], info["ram_free_mb"] = vm.total / 1e6, vm.available / 1e6
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
            name, mem = [x.strip() for x in out.split(",")]
            info["gpu"], info["vram_total_mb"] = name, float(mem)
        except Exception:
            pass
    return info

def fits(model_size_bytes, hw, margin=1.3):
    """True if the model (x margin for KV cache/overhead) fits in VRAM, else in free RAM.
    Unknown hardware -> assume it fits."""
    need = model_size_bytes / 1e6 * margin
    budget = hw.get("vram_total_mb") or hw.get("ram_free_mb")
    return True if budget is None else need <= budget
