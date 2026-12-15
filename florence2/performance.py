"""Device/memory helpers and batch performance summary."""

import os

try:
    import psutil
except Exception:
    psutil = None


def device_report(torch_module=None):
    info = {
        "cuda_available": False,
        "device": "cpu",
        "gpu_name": None,
        "gpu_memory_allocated_mb": None,
        "gpu_memory_reserved_mb": None,
        "cpu_rss_mb": None,
    }
    if psutil is not None:
        try:
            proc = psutil.Process(os.getpid())
            info["cpu_rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
    torch_mod = torch_module
    if torch_mod is None:
        try:
            import torch as torch_mod
        except Exception:
            return info
    try:
        info["cuda_available"] = bool(torch_mod.cuda.is_available())
        if info["cuda_available"]:
            info["device"] = "cuda"
            try:
                info["gpu_name"] = torch_mod.cuda.get_device_name(0)
                info["gpu_memory_allocated_mb"] = round(
                    torch_mod.cuda.memory_allocated(0) / (1024 * 1024), 1)
                info["gpu_memory_reserved_mb"] = round(
                    torch_mod.cuda.memory_reserved(0) / (1024 * 1024), 1)
            except Exception:
                pass
    except Exception:
        pass
    return info


def summarize_runs(run_times_ms, device, successes, failures, extra=None):
    times = [t for t in run_times_ms if t is not None]
    summary = {
        "images_tested": successes + failures,
        "successful_runs": successes,
        "failed_runs": failures,
        "device": device,
        "average_inference_time_ms": round(sum(times) / len(times), 1) if times else None,
        "minimum_ms": round(min(times), 1) if times else None,
        "maximum_ms": round(max(times), 1) if times else None,
    }
    if extra:
        summary.update(extra)
    return summary


def format_performance_summary(summary):
    return (
        f"Images Tested: {summary.get('images_tested')}\n"
        f"Average Inference Time: {summary.get('average_inference_time_ms')} ms\n"
        f"Minimum: {summary.get('minimum_ms')} ms\n"
        f"Maximum: {summary.get('maximum_ms')} ms\n"
        f"Device: {summary.get('device')}\n"
        f"Successful Runs: {summary.get('successful_runs')}\n"
        f"Failed Runs: {summary.get('failed_runs')}\n"
    )
