"""Load Florence-2 once; reuse for subsequent images. Init is separate from inference."""

import time

from florence2.exceptions import Florence2Unavailable
from florence2.performance import device_report

TASK_PROMPTS = {
    "od": "<OD>",
    "caption": "<MORE_DETAILED_CAPTION>",
    "dense_region_caption": "<DENSE_REGION_CAPTION>",
    "region_proposal": "<REGION_PROPOSAL>",
    "open_vocab": "<OPEN_VOCABULARY_DETECTION>",
    "phrase_grounding": "<CAPTION_TO_PHRASE_GROUNDING>",
}


class _MockProcessor:
    def __call__(self, text=None, images=None, return_tensors=None):
        class _Inputs(dict):
            def to(self, device):
                return self
        return _Inputs({"input_ids": None})

    def batch_decode(self, ids, skip_special_tokens=False):
        return ["mock"]

    def post_process_generation(self, text, task, image_size):
        w, h = image_size
        if task in ("<OD>", "<DENSE_REGION_CAPTION>", "<REGION_PROPOSAL>"):
            return {
                task: {
                    "bboxes": [[w * 0.1, h * 0.1, w * 0.4, h * 0.4],
                               [w * 0.5, h * 0.3, w * 0.8, h * 0.7]],
                    "labels": ["component", "assembly region"],
                }
            }
        if task in ("<OPEN_VOCABULARY_DETECTION>", "<CAPTION_TO_PHRASE_GROUNDING>"):
            return {
                task: {
                    "bboxes": [[w * 0.2, h * 0.2, w * 0.35, h * 0.35]],
                    "labels": ["checkpoint"],
                }
            }
        return {task: "Mock industrial part image with visible fasteners and frame."}


class _MockModel:
    device = "cpu"
    dtype = None

    def generate(self, **kwargs):
        return [[0]]

    def to(self, device):
        self.device = str(device)
        return self

    def eval(self):
        return self


def _instantiate_florence(model_id, dtype):
    """Prefer native transformers Florence-2 (v4.51+/v5); fall back to trust_remote_code."""
    candidates = [model_id]
    if model_id.startswith("microsoft/Florence-2"):
        alt = model_id.replace("microsoft/", "florence-community/", 1)
        if alt not in candidates:
            candidates.append(alt)
    last_error = None
    for cid in candidates:
        try:
            from transformers import Florence2ForConditionalGeneration, Florence2Processor
            processor = Florence2Processor.from_pretrained(cid)
            try:
                model = Florence2ForConditionalGeneration.from_pretrained(
                    cid, torch_dtype=dtype, attn_implementation="eager")
            except TypeError:
                model = Florence2ForConditionalGeneration.from_pretrained(
                    cid, torch_dtype=dtype)
            print(f"[Florence-2] Using native transformers Florence-2 classes ({cid})")
            return processor, model
        except Exception as e:
            last_error = e
            print(f"[Florence-2] Native load failed for {cid}: {e}")
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
            processor = AutoProcessor.from_pretrained(cid, trust_remote_code=True)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    cid, torch_dtype=dtype, trust_remote_code=True,
                    attn_implementation="eager")
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(
                    cid, torch_dtype=dtype, trust_remote_code=True)
            print(f"[Florence-2] Using trust_remote_code checkpoint ({cid})")
            return processor, model
        except Exception as e:
            last_error = e
            print(f"[Florence-2] Remote-code load failed for {cid}: {e}")
    raise Florence2Unavailable(f"Could not load Florence-2 ({model_id}): {last_error}")


class Florence2Loader:
    """Singleton-style loader: load() once, then reuse model/processor."""

    def __init__(self):
        self.model = None
        self.processor = None
        self.device = "cpu"
        self.dtype_name = "float32"
        self.model_id = None
        self.loaded = False
        self.mock = False
        self.load_time_ms = None
        self.load_error = None
        self.device_info = device_report()

    def unload(self):
        self.model = None
        self.processor = None
        self.loaded = False
        self.load_error = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def load(self, model_id, use_mock=False):
        if self.loaded and self.model is not None and self.model_id == model_id and self.mock == use_mock:
            print(f"[Florence-2] Reusing loaded model on {self.device} ({self.model_id})")
            return self.status_dict()

        self.unload()
        self.model_id = model_id
        self.mock = bool(use_mock)
        t0 = time.perf_counter()
        try:
            if use_mock:
                self.processor = _MockProcessor()
                self.model = _MockModel()
                self.device = "cpu"
                self.device_info = device_report()
                self.loaded = True
                self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                print(f"[Florence-2] Mock model loaded in {self.load_time_ms} ms (experimental)")
                return self.status_dict()

            try:
                import torch
            except Exception as e:
                raise Florence2Unavailable(
                    f"Florence-2 dependencies missing ({e}). "
                    "Install: pip install -r requirements-florence.txt"
                ) from e

            self.device_info = device_report(torch)
            cuda_ok = bool(torch.cuda.is_available())
            self.device = "cuda" if cuda_ok else "cpu"
            if cuda_ok:
                print("[Florence-2] CUDA available — loading on GPU")
                dtype = torch.float16
                self.dtype_name = "float16"
            else:
                print("[Florence-2] CUDA unavailable — falling back to CPU")
                dtype = torch.float32
                self.dtype_name = "float32"

            print(f"[Florence-2] Loading {model_id} (once)...")
            self.processor, self.model = _instantiate_florence(model_id, dtype)
            self.model.to(self.device)
            self.model.eval()
            self.loaded = True
            self.load_error = None
            self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.device_info = device_report(torch)
            print(
                f"[Florence-2] Model loaded successfully on {self.device} "
                f"in {self.load_time_ms} ms"
            )
            return self.status_dict()
        except Florence2Unavailable:
            self.loaded = False
            self.load_error = "Florence-2 unavailable"
            raise
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg or "cuda" in msg:
                if "cuda" in self.device:
                    print("[Florence-2] GPU memory error — retrying on CPU")
                    try:
                        import torch
                        torch.cuda.empty_cache()
                        self.device = "cpu"
                        self.dtype_name = "float32"
                        self.processor, self.model = _instantiate_florence(
                            model_id, torch.float32)
                        self.model.to("cpu")
                        self.model.eval()
                        self.loaded = True
                        self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        print(f"[Florence-2] CPU fallback loaded in {self.load_time_ms} ms")
                        return self.status_dict()
                    except Exception as e2:
                        self.loaded = False
                        self.load_error = str(e2)
                        raise Florence2Unavailable(f"Insufficient GPU memory and CPU fallback failed: {e2}") from e2
            self.loaded = False
            self.load_error = str(e)
            raise Florence2Unavailable(str(e)) from e
        except Exception as e:
            self.loaded = False
            self.load_error = str(e)
            print(f"[Florence-2] Model load failed: {e}")
            raise Florence2Unavailable(str(e)) from e

    def status_dict(self):
        return {
            "loaded": self.loaded,
            "model_id": self.model_id,
            "device": self.device if self.loaded else self.device_info.get("device", "cpu"),
            "dtype": self.dtype_name,
            "mock": self.mock,
            "load_time_ms": self.load_time_ms,
            "load_error": self.load_error,
            "message": (
                "Model loaded successfully" if self.loaded
                else (self.load_error or "Florence-2 not loaded")
            ),
            "device_info": self.device_info,
            "experimental": True,
        }
