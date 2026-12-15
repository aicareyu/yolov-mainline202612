"""Local VLM reasoning via Ollama (Llama 3.2 Vision) — server-side only.

Primary inspection uses YOLO + ROI. This module provides optional reasoning
over YOLO results for ambiguous or missing checkpoints.
"""

import base64
import json
import os
import re

import cv2
import requests

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
VLM_MODEL = os.environ.get("VLM_MODEL", "llama3.2-vision")
VLM_TIMEOUT = int(os.environ.get("VLM_TIMEOUT", "180"))


def _encode_image(image_path, max_dim=1536):
    """Read image, optionally downscale, return base64 JPEG."""
    img = cv2.imread(image_path)
    if img is None:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return base64.b64encode(buf).decode("utf-8")


def _parse_json_response(text):
    """Extract JSON object from model output."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"summary": text, "checkpoints": []}


def check_vlm_status():
    """Check whether Ollama is running and the configured VLM model is available."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if not r.ok:
            return {
                "configured": True,
                "working": False,
                "model": VLM_MODEL,
                "message": f"Ollama returned HTTP {r.status_code}",
            }
        models = [m.get("name", "") for m in r.json().get("models", [])]
        model_ready = any(
            name == VLM_MODEL or name.startswith(f"{VLM_MODEL}:")
            for name in models
        )
        if model_ready:
            return {
                "configured": True,
                "working": True,
                "model": VLM_MODEL,
                "message": f"Local VLM ready ({VLM_MODEL})",
                "available_models": models,
            }
        return {
            "configured": True,
            "working": False,
            "model": VLM_MODEL,
            "message": f"Ollama running but '{VLM_MODEL}' not pulled. Run: ollama pull {VLM_MODEL}",
            "available_models": models,
        }
    except requests.ConnectionError:
        return {
            "configured": False,
            "working": False,
            "model": VLM_MODEL,
            "message": "Ollama not running. Start with: ollama serve",
        }
    except Exception as e:
        return {
            "configured": False,
            "working": False,
            "model": VLM_MODEL,
            "message": str(e),
        }


def build_reasoning_prompt(camera_view, checkpoint_results, view_description):
    """Build prompt for VLM to reason over YOLO + ROI checkpoint results."""
    lines = []
    for cp in checkpoint_results:
        status = cp.get("current_status", "Not Detected")
        roi = cp.get("roi", [0, 0])
        lines.append(
            f"  - id={cp['id']}, acpd={cp.get('acpd', '')}: \"{cp['name']}\" "
            f"[YOLO+ROI status: {status}] at ROI ({roi[0]:.2f}, {roi[1]:.2f})"
        )
    checkpoint_block = "\n".join(lines)
    return f"""You are an EV scooter assembly QA expert reviewing YOLO + ROI inspection results.

Camera view: {camera_view}
Scene: {view_description}

YOLO detected bolts and matched them to calibrated ROI checkpoints. Review the factory photo and the YOLO results below. For each checkpoint, confirm or challenge the YOLO status and explain your reasoning.

Checkpoints:
{checkpoint_block}

Rules:
- YOLO + ROI is the primary inspection method — only override when the photo clearly shows otherwise.
- "Present" = part/bolt visible and reasonably installed.
- "Missing" = part clearly absent or not installed.
- "Not Detected" = YOLO found no bolt near the ROI; use vision to decide if truly missing or a detection miss.
- For orientation checks, accept Present unless clearly reversed.

Return ONLY valid JSON (no markdown):
{{
  "checkpoints": [
    {{
      "id": 1,
      "yolo_status": "Present",
      "recommended_status": "Present",
      "reason": "brief explanation"
    }}
  ],
  "summary": "one-line overall assessment",
  "confidence": "high|medium|low"
}}"""


def run_vlm_reasoning(image_path, camera_view, checkpoint_results, view_description):
    """Call local Llama 3.2 Vision via Ollama to reason over YOLO + ROI results."""
    status = check_vlm_status()
    if not status.get("working"):
        raise RuntimeError(status.get("message", "Local VLM not available"))

    prompt = build_reasoning_prompt(camera_view, checkpoint_results, view_description)
    image_b64 = _encode_image(image_path)

    payload = {
        "model": VLM_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 4096},
    }

    r = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json=payload,
        timeout=VLM_TIMEOUT,
    )
    if not r.ok:
        raise RuntimeError(f"Ollama API error {r.status_code}: {r.text[:500]}")

    content = r.json().get("message", {}).get("content", "")
    parsed = _parse_json_response(content)
    parsed["model"] = VLM_MODEL
    parsed["source"] = "local_vlm"
    return parsed
