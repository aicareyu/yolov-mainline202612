"""Florence-2 inference (requires a loaded Florence2Loader)."""

import time

from florence2.exceptions import Florence2Unavailable, FlorenceInferenceError
from florence2.model_loader import TASK_PROMPTS
from florence2.preprocessing import bgr_to_pil
from florence2.result_parser import parse_florence_output


def _move_inputs(inputs, device):
    if hasattr(inputs, "to"):
        try:
            return inputs.to(device)
        except Exception:
            pass
    if isinstance(inputs, dict):
        moved = {}
        for k, v in inputs.items():
            moved[k] = v.to(device) if hasattr(v, "to") else v
        return moved
    return inputs


def run_task(loader, image_bgr, task_key, extra_text="", max_new_tokens=1024):
    """Run one Florence-2 vision task. Returns parsed dict + timings."""
    if loader is None or not loader.loaded or loader.model is None:
        raise Florence2Unavailable("Florence-2 model is not loaded")

    prompt = TASK_PROMPTS.get(task_key, task_key)
    if extra_text:
        prompt = f"{prompt}{extra_text}"

    pil = bgr_to_pil(image_bgr)
    h, w = image_bgr.shape[:2]
    t0 = time.perf_counter()
    try:
        inputs = loader.processor(text=prompt, images=pil, return_tensors="pt")
        inputs = _move_inputs(inputs, loader.device)
        generate_kwargs = {"max_new_tokens": int(max_new_tokens)}
        if isinstance(inputs, dict):
            generated = loader.model.generate(**inputs, **generate_kwargs)
        else:
            generated = loader.model.generate(inputs, **generate_kwargs)
        decoded = loader.processor.batch_decode(generated, skip_special_tokens=False)[0]
        task_tag = prompt.split(">")[0] + ">" if prompt.startswith("<") else prompt
        parsed = loader.processor.post_process_generation(
            decoded, task=task_tag, image_size=(pil.width, pil.height))
        structured = parse_florence_output(parsed, w, h)
    except FlorenceInferenceError:
        raise
    except Exception as e:
        print(f"[Florence-2] Inference failed ({task_key}): {e}")
        raise FlorenceInferenceError(str(e)) from e

    infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    print(f"[Florence-2] Task {task_key} inference_time_ms={infer_ms} device={loader.device}")
    structured["task"] = task_key
    structured["prompt"] = prompt
    structured["inference_time_ms"] = infer_ms
    return structured
