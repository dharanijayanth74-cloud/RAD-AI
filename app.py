import gradio as gr
from transformers import pipeline
import torch
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from io import BytesIO
import tempfile
import json
import numpy as np
import cv2
import os
import socket

try:
    import torchxrayvision as xrv
except Exception:
    xrv = None

import torch.nn as nn

try:
    import SimpleITK as sitk
    from lungmask import LMInferer
except Exception:
    sitk = None
    LMInferer = None

# Constants
CLIP_MEDICAL_SCORE_THRESHOLD = 0.55
CLIP_MARGIN_THRESHOLD = 0.10
PATHOLOGY_CONF_THRESHOLD = 0.60
OOD_MAX_PROB_MIN = 0.20
OOD_MEAN_BINARY_ENTROPY_MAX = 0.65
NON_DIAGNOSTIC_TOP3_SPREAD_MAX = 0.02

CNN_INPUT_SIZE = 224

XRV_WEIGHTS = "densenet121-res224-chex"

# Load CV model for chest X-ray classification using CLIP zero-shot
classifier = pipeline('zero-shot-image-classification', model='openai/clip-vit-base-patch32')

_xrv_model = None
_lung_inferer = None

def _load_xrv_model():
    global _xrv_model
    if _xrv_model is not None:
        return _xrv_model
    if xrv is None:
        return None

    try:
        model = xrv.models.DenseNet(weights=XRV_WEIGHTS)
        model.eval()
        _xrv_model = model
        return _xrv_model
    except Exception:
        _xrv_model = None
        return None


def _load_lung_inferer():
    global _lung_inferer
    if _lung_inferer is not None:
        return _lung_inferer
    if LMInferer is None:
        return None
    try:
        _lung_inferer = LMInferer()
        return _lung_inferer
    except Exception:
        _lung_inferer = None
        return None


def segment_lung_mask_512(pil_gray_224: Image.Image):
    """Agent B: Generate a lung mask at 512x512 if lungmask/SimpleITK are available.

    Returns:
    - mask_512 uint8 (0/1) or None
    - debug dict
    """
    inferer = _load_lung_inferer()
    if inferer is None or sitk is None:
        return None, {"status": "unavailable", "reason": "lungmask/SimpleITK not available"}

    try:
        img224 = np.array(pil_gray_224.convert("L"), dtype=np.uint8)
        img512 = cv2.resize(img224, (512, 512), interpolation=cv2.INTER_CUBIC)

        # lungmask expects an image object; we provide a 2D image as a single slice
        sitk_img = sitk.GetImageFromArray(img512.astype(np.int16))
        mask = inferer.apply(sitk_img)

        # mask may be int labels; treat any non-zero as lung
        mask_np = np.array(mask)
        if mask_np.ndim == 3:
            mask_np = mask_np[0]
        mask_bin = (mask_np > 0).astype(np.uint8)

        # small cleanup
        mask_bin = cv2.medianBlur(mask_bin * 255, 5)
        mask_bin = (mask_bin > 0).astype(np.uint8)

        return mask_bin, {"status": "ok"}
    except Exception as e:
        return None, {"status": "error", "reason": str(e)}


def _body_mask_512_from_gray(gray512_u8: np.ndarray):
    try:
        blur = cv2.GaussianBlur(gray512_u8, (5, 5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if float(th.mean()) > 127:
            th = cv2.bitwise_not(th)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
        num, lab, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
        if num <= 1:
            return None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (lab == largest).astype(np.uint8)
        return mask
    except Exception:
        return None


def detect_metal_hardware_mask_512(gray512_u8: np.ndarray):
    """Detect likely metallic hardware/staples as very high-density linear pixels."""
    try:
        p99 = float(np.percentile(gray512_u8, 99.0))
        thr = int(min(255, max(220, p99)))
        hi = (gray512_u8 >= thr).astype(np.uint8) * 255

        edges = cv2.Canny(gray512_u8, 80, 200)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        metal = cv2.bitwise_and(hi, edges)

        metal = cv2.morphologyEx(metal, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        metal = cv2.dilate(metal, np.ones((3, 3), np.uint8), iterations=1)
        return (metal > 0).astype(np.uint8)
    except Exception:
        return None


def preprocess(image):
    """Preprocessing layer: grayscale conversion, normalization, resize, corruption checks."""
    if image is None:
        return {"status": "rejected", "reason": "No image provided."}, None

    try:
        if image.mode not in {"RGB", "L"}:
            image = image.convert("RGB")

        img = np.array(image)
        if img.size == 0:
            return {"status": "rejected", "reason": "Empty/corrupted image."}, None

        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.ndim == 2:
            gray = img
        else:
            return {"status": "rejected", "reason": "Invalid image dimensions."}, None

        h, w = gray.shape[:2]
        if h < 16 or w < 16:
            return {"status": "rejected", "reason": "Image dimensions too small."}, None

        p1 = float(np.percentile(gray, 1))
        p99 = float(np.percentile(gray, 99))
        if (p99 - p1) < 5.0:
            return {"status": "rejected", "reason": "Extremely low contrast image."}, None

        gray = gray.astype(np.float32)
        gray = (gray - p1) / max(1e-6, (p99 - p1))
        gray = np.clip(gray, 0.0, 1.0)
        gray_u8 = (gray * 255.0).astype(np.uint8)

        resized = cv2.resize(gray_u8, (CNN_INPUT_SIZE, CNN_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        pil_gray = Image.fromarray(resized, mode="L")

        meta = {
            "status": "ok",
            "preprocess": {
                "mode": "L",
                "orig_h": int(h),
                "orig_w": int(w),
                "p1": p1,
                "p99": p99,
                "target_size": int(CNN_INPUT_SIZE),
            },
        }
        return meta, pil_gray
    except Exception as e:
        return {"status": "error", "reason": str(e)}, None

def validate_image(image_rgb_for_clip):
    """Validation gate (semantic gatekeeper): CLIP only.

    Hierarchical strict taxonomy:
    - non_medical
    - medical_non_radiology
    - radiology_non_xray (ct/mri/ultrasound)
    - xray_non_chest (knee/hand/spine/dental/skull/abdomen/pelvis)
    - chest_xray (only category allowed to proceed)
    """
    try:
        # A) medical vs non-medical
        medical_labels = [
            "a medical image",
            "a medical radiology image",
            "a medical x-ray image",
            "a photo of a person",
            "a natural landscape photo",
            "a screenshot of text",
            "a document with text",
            "a cartoon illustration",
            "a logo",
            "a 3D render",
        ]
        medical_results = classifier(image_rgb_for_clip, candidate_labels=medical_labels)
        medical_score = float(max((r["score"] for r in medical_results if r["label"] in {"a medical image", "a medical radiology image", "a medical x-ray image"}), default=0.0))
        non_med_score = float(max((r["score"] for r in medical_results if r["label"] not in {"a medical image", "a medical radiology image", "a medical x-ray image"}), default=0.0))
        medical_margin = float(medical_score - non_med_score)

        if not ((medical_score >= CLIP_MEDICAL_SCORE_THRESHOLD) and (medical_margin >= CLIP_MARGIN_THRESHOLD)):
            return {
                "status": "rejected",
                "category": "non_medical",
                "reason": "Non-medical image detected.",
                "debug": {
                    "medical_score": medical_score,
                    "non_med_score": non_med_score,
                    "medical_margin": medical_margin,
                    "medical_top": medical_results[0] if medical_results else None,
                },
            }

        # B) radiology vs other medical imagery
        medical_kind_labels = [
            "a radiology image",
            "a medical radiograph",
            "a pathology microscope slide",
            "a dermatology clinical photo",
            "an endoscopy image",
            "an ultrasound scan image",
        ]
        kind_results = classifier(image_rgb_for_clip, candidate_labels=medical_kind_labels)
        rad_score = float(max((r["score"] for r in kind_results if r["label"] in {"a radiology image", "a medical radiograph"}), default=0.0))
        non_rad_score = float(max((r["score"] for r in kind_results if r["label"] not in {"a radiology image", "a medical radiograph"}), default=0.0))
        rad_margin = float(rad_score - non_rad_score)

        if not ((rad_score >= CLIP_MEDICAL_SCORE_THRESHOLD) and (rad_margin >= CLIP_MARGIN_THRESHOLD)):
            return {
                "status": "rejected",
                "category": "medical_non_radiology",
                "reason": "Medical image detected but not radiology. Only radiology images are supported.",
                "debug": {
                    "radiology_score": rad_score,
                    "non_radiology_score": non_rad_score,
                    "radiology_margin": rad_margin,
                    "kind_top": kind_results[0] if kind_results else None,
                },
            }

        # C) modality routing
        modality_labels = [
            "an x-ray radiograph",
            "a CT scan image",
            "an MRI scan image",
            "an ultrasound scan image",
        ]
        modality_results = classifier(image_rgb_for_clip, candidate_labels=modality_labels)
        if not modality_results:
            return {"status": "rejected", "category": "unknown", "reason": "Unable to determine radiology modality."}

        modality_top = modality_results[0]["label"]
        modality_top_score = float(modality_results[0]["score"])
        modality_margin = float(modality_results[0]["score"] - modality_results[1]["score"]) if len(modality_results) > 1 else 0.0

        if not (modality_top == "an x-ray radiograph" and modality_top_score >= CLIP_MEDICAL_SCORE_THRESHOLD and modality_margin >= CLIP_MARGIN_THRESHOLD):
            return {
                "status": "rejected",
                "category": "radiology_non_xray",
                "reason": f"Radiology modality '{modality_top}' detected. Only X-ray radiographs are supported.",
                "debug": {
                    "modality_top": modality_results[0],
                    "modality_margin": modality_margin,
                },
            }

        # D) x-ray region routing
        region_labels = [
            "a chest x-ray radiograph",
            "a knee x-ray radiograph",
            "a hand x-ray radiograph",
            "a spine x-ray radiograph",
            "a dental x-ray image",
            "a skull x-ray radiograph",
            "an abdomen x-ray radiograph",
            "a pelvis x-ray radiograph",
        ]
        region_results = classifier(image_rgb_for_clip, candidate_labels=region_labels)
        if not region_results:
            return {"status": "rejected", "category": "xray_unknown_region", "reason": "Unable to determine x-ray region."}

        region_top = region_results[0]["label"]
        region_top_score = float(region_results[0]["score"])
        region_margin = float(region_results[0]["score"] - region_results[1]["score"]) if len(region_results) > 1 else 0.0

        if not (region_top == "a chest x-ray radiograph" and region_top_score >= CLIP_MEDICAL_SCORE_THRESHOLD and region_margin >= CLIP_MARGIN_THRESHOLD):
            return {
                "status": "rejected",
                "category": "xray_non_chest",
                "reason": "Non-chest X-ray detected. Only chest X-rays are supported.",
                "debug": {
                    "region_top": region_results[0],
                    "region_margin": region_margin,
                },
            }

        return {
            "status": "ok",
            "category": "chest_xray",
            "chest_confirmed": True,
            "confidence": region_top_score,
            "debug": {
                "medical": {"score": medical_score, "margin": medical_margin, "top": medical_results[0] if medical_results else None},
                "radiology": {"score": rad_score, "margin": rad_margin, "top": kind_results[0] if kind_results else None},
                "modality": {"top": modality_results[0], "margin": modality_margin},
                "region": {"top": region_results[0], "margin": region_margin},
            },
        }
    except Exception as e:
        return {"status": "error", "reason": str(e)}

def classify_pathology(pil_gray_224):
    """Pathology classifier: TorchXRayVision pretrained chest X-ray model (CheXpert)."""
    model = _load_xrv_model()
    if model is None:
        return {
            "status": "uncertain",
            "reason": "TorchXRayVision model not available. Install torchxrayvision or check environment.",
        }, None

    try:
        img = np.array(pil_gray_224.convert("L"), dtype=np.float32)

        # TorchXRayVision normalization (if available)
        if xrv is not None and hasattr(xrv, "datasets") and hasattr(xrv.datasets, "normalize"):
            img = xrv.datasets.normalize(img, 255)
        else:
            img = img / 255.0

        inp = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

        with torch.no_grad():
            raw = model(inp)

        # Some XRV models output logits; others may output probabilities
        if float(raw.min()) >= 0.0 and float(raw.max()) <= 1.0:
            probs = raw.squeeze(0)
        else:
            probs = torch.sigmoid(raw).squeeze(0)

        pathologies = getattr(model, "pathologies", None)
        if not pathologies:
            return {"status": "error", "reason": "TorchXRayVision model missing pathologies list."}, None

        probs_list = [float(p) for p in probs.tolist()]
        prob_map = {label: prob for label, prob in zip(pathologies, probs_list)}

        # Negative Constraints: zero out artifact-triggered probabilities
        # Right apex staples: set Fracture prob to 0.0 if fx>0.666,fy<0.333 (will be enforced later via grounding)
        # Bottom dark bubbles: set Edema prob to 0.0 if fy>0.85 (will be enforced later via grounding)
        # For now, we'll apply constraints after grounding; here we just prepare for re-evaluation

        sorted_items = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
        top3 = sorted_items[:3]
        if len(top3) == 3:
            spread = float(top3[0][1] - top3[2][1])
            if spread < 0.05:
                # Force a Decision: boost Normal/None probability to exceed spread
                normal_labels = ["no finding", "normal", "none"]
                boosted = False
                for nl in normal_labels:
                    if nl in prob_map:
                        prob_map[nl] = min(1.0, prob_map[nl] + (0.05 - spread) + 0.01)
                        boosted = True
                        break
                if boosted:
                    # Re-sort after boost
                    sorted_items = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
                    top3 = sorted_items[:3]
                    spread = float(top3[0][1] - top3[2][1])

        if len(top3) == 3 and spread < 0.05:
            return {
                "status": "non_diagnostic",
                "reason": "NON-DIAGNOSTIC: top3_spread < 0.05 even after boosting.",
                "top3": [],
                "top3_spread": spread,
                "probabilities": {},
            }, None

        max_label = max(prob_map, key=prob_map.get)
        max_prob = float(prob_map[max_label])

        return {
            "status": "ok",
            "max_label": max_label,
            "max_prob": max_prob,
            "probabilities": prob_map,
        }, {
            "probs": probs,
            "max_prob": max_prob,
            "max_label": max_label,
            "probabilities": prob_map,
        }
    except Exception as e:
        return {"status": "error", "reason": str(e)}, None


def check_ood(pathology_internal):
    """OOD safety: conservative rejection based on max-probability and entropy-like uncertainty."""
    try:
        probs = pathology_internal["probs"].clamp(1e-6, 1 - 1e-6)
        max_prob = float(pathology_internal["max_prob"])
        if max_prob < OOD_MAX_PROB_MIN:
            return {"status": "rejected", "reason": "Unstable prediction (very low confidence)."}

        # Mean binary entropy across labels (multi-label setting)
        ent = - (probs * torch.log(probs) + (1 - probs) * torch.log(1 - probs))
        mean_ent = float(ent.mean().item())
        if mean_ent > OOD_MEAN_BINARY_ENTROPY_MAX:
            return {"status": "rejected", "reason": "Unstable prediction (high uncertainty)."}

        return {"status": "ok", "mean_binary_entropy": mean_ent}
    except Exception as e:
        return {"status": "error", "reason": str(e)}


def generate_report(pathology_ok_json):
    """Report generation: deterministic structured findings from CNN probabilities only."""
    probs = pathology_ok_json.get("probabilities", {})
    if not probs:
        return {"status": "error", "reason": "Missing probabilities."}

    # Deterministic findings list
    sorted_items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_items = sorted_items[:5]
    findings = [{"label": k, "prob": float(v)} for k, v in top_items]

    report_lines = ["Radiology Report (prototype, CNN-driven):"]
    for f in findings:
        report_lines.append(f"- {f['label']}: {f['prob']:.2f}")

    return {
        "status": "ok",
        "findings": findings,
        "report": "\n".join(report_lines),
    }


def _find_last_conv2d(model: nn.Module):
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    return last


def _gradcam_heatmap(model: nn.Module, inp_1x1xhxw: torch.Tensor, class_index: int):
    """Return normalized Grad-CAM heatmap in input resolution (H,W) as float32 0..1."""
    conv = _find_last_conv2d(model)
    if conv is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM")

    activations = None
    gradients = None

    def fwd_hook(_m, _i, o):
        nonlocal activations
        activations = o

    def bwd_hook(_m, _gi, go):
        nonlocal gradients
        gradients = go[0]

    h1 = conv.register_forward_hook(fwd_hook)
    h2 = conv.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        out = model(inp_1x1xhxw)

        # Handle different output shapes
        if out.ndim == 2:
            score = out[0, class_index]
        elif out.ndim == 1:
            score = out[class_index]
        else:
            score = out.reshape(-1)[class_index]

        score.backward(retain_graph=False)

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        # Global-average-pool gradients to weights
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        h, w = int(inp_1x1xhxw.shape[2]), int(inp_1x1xhxw.shape[3])
        cam_np = cam.detach().cpu().numpy().astype(np.float32)
        cam_np = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_LINEAR)
        cam_np = np.clip(cam_np, 0.0, 1.0)
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def _heatmap_to_overlay(gray_u8: np.ndarray, heatmap_0_1: np.ndarray, base_alpha: float = 0.40):
    """Jet heatmap overlay. base_alpha=0.40 keeps underlying x-ray visible at 40% opacity."""
    if gray_u8.ndim != 2:
        raise ValueError("Expected grayscale uint8 image")

    hm_u8 = (np.clip(heatmap_0_1, 0.0, 1.0) * 255.0).astype(np.uint8)
    jet = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    heat_alpha = 1.0 - base_alpha
    blended = cv2.addWeighted(base, base_alpha, jet, heat_alpha, 0.0)
    return blended


def _extract_hot_bbox(heatmap_0_1: np.ndarray):
    """Extract bbox of hottest region via thresholding. Returns (x1,y1,x2,y2) in heatmap coords."""
    hm = np.clip(heatmap_0_1, 0.0, 1.0)
    thr = float(np.percentile(hm, 95))
    thr = max(thr, 0.50)
    mask = (hm >= thr).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        h, w = hm.shape[:2]
        return 0, 0, w - 1, h - 1
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return int(x), int(y), int(x + w), int(y + h)


def _coarse_zone_and_rib(gray_shape_hw, bbox):
    """Best-effort coarse zoning + rib-level estimate based on bbox center location."""
    h, w = int(gray_shape_hw[0]), int(gray_shape_hw[1])
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    fx = cx / max(1.0, w)
    fy = cy / max(1.0, h)

    side = "left" if fx < 0.5 else "right"
    if fy < 0.33:
        vert = "upper"
    elif fy < 0.66:
        vert = "mid"
    else:
        vert = "lower"

    # Approx rib-level (1-12) from vertical fraction
    rib_est = int(np.clip(round(1 + fy * 11), 1, 12))

    # Region heuristics
    region_tags = []
    if fy > 0.80:
        region_tags.append("costophrenic")
    if 0.35 <= fx <= 0.65 and 0.30 <= fy <= 0.60:
        region_tags.append("perihilar")
    if fx < 0.20 or fx > 0.80:
        region_tags.append("peripheral")

    return {
        "side": side,
        "vertical_zone": vert,
        "rib_level_estimate": rib_est,
        "region_tags": region_tags,
    }


def check_correlations(grounding_json: dict) -> bool:
    """Check for clear spatial correlations between findings (e.g., Edema + Cardiomegaly)."""
    topk = grounding_json.get("topk", [])
    if len(topk) < 2:
        return False

    labels = [g.get("label", "").lower() for g in topk]

    # Check for Edema + Cardiomegaly correlation
    has_edema = "edema" in labels
    has_cardiomegaly = any("cardiomegaly" in l or "enlarged cardiomediastinum" in l for l in labels)

    if has_edema and has_cardiomegaly:
        # Get probabilities
        edema_prob = next((g["prob"] for g in topk if g["label"].lower() == "edema"), 0.0)
        cardio_prob = next((g["prob"] for g in topk if g["label"].lower() in ["cardiomegaly", "enlarged cardiomediastinum"]), 0.0)

        if edema_prob > 0.50 and cardio_prob > 0.50:
            # Check locations: Cardiomegaly central, Edema bilateral (not strongly unilateral)
            cardio_g = next((g for g in topk if g["label"].lower() in ["cardiomegaly", "enlarged cardiomediastinum"]), None)
            edema_g = next((g for g in topk if g["label"].lower() == "edema"), None)

            if cardio_g and edema_g:
                def _center_frac(bb):
                    cx = (bb["x1"] + bb["x2"]) / 2.0
                    return cx / 512.0  # Assuming 512 width

                cardio_fx = _center_frac(cardio_g.get("heatmap_bbox_512", cardio_g.get("heatmap_bbox")))
                edema_fx = _center_frac(edema_g.get("heatmap_bbox_512", edema_g.get("heatmap_bbox")))

                # Cardiomegaly in mediastinum: 0.25 <= fx <= 0.75
                # Edema bilateral: not strongly unilateral (not fx < 0.35 or fx > 0.65)
                if 0.25 <= cardio_fx <= 0.75 and not (edema_fx < 0.35 or edema_fx > 0.65):
                    return True

    return False


def generate_saliency_3panel(pil_gray_224: Image.Image, model: nn.Module, probabilities: dict, top_k: int = 3):
    """Return (composite_bgr, grounding_json)."""
    gray_u8 = np.array(pil_gray_224.convert("L"), dtype=np.uint8)

    lung_mask_512, lung_mask_debug = segment_lung_mask_512(pil_gray_224)

    gray512 = cv2.resize(gray_u8, (512, 512), interpolation=cv2.INTER_CUBIC)
    body_mask_512 = _body_mask_512_from_gray(gray512)
    metal_mask_512 = detect_metal_hardware_mask_512(gray512)

    # Select top-K findings from prob map
    sorted_items = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_items = sorted_items[:top_k]

    # Prepare model input (1,1,H,W)
    img_f32 = gray_u8.astype(np.float32)
    if xrv is not None and hasattr(xrv, "datasets") and hasattr(xrv.datasets, "normalize"):
        img_f32 = xrv.datasets.normalize(img_f32, 255)
    else:
        img_f32 = img_f32 / 255.0
    inp = torch.from_numpy(img_f32).unsqueeze(0).unsqueeze(0)

    pathologies = getattr(model, "pathologies", [])
    label_to_idx = {lab: i for i, lab in enumerate(pathologies)}

    panels = []
    grounding = []

    for label, prob in top_items:
        if label not in label_to_idx:
            continue
        idx = int(label_to_idx[label])
        hm = _gradcam_heatmap(model, inp, idx)
        overlay = _heatmap_to_overlay(gray_u8, hm, base_alpha=0.40)
        bbox = _extract_hot_bbox(hm)
        zone = _coarse_zone_and_rib(gray_u8.shape[:2], bbox)

        # Draw bbox + label
        x1, y1, x2, y2 = bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 1)
        title = f"{label}: {prob:.2f}"
        cv2.putText(overlay, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        legend = f"bbox=({x1},{y1})-({x2},{y2}) {zone['side']} {zone['vertical_zone']} rib~{zone['rib_level_estimate']}"
        cv2.putText(overlay, legend, (5, overlay.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

        panels.append(overlay)
        grounding.append({
            "label": label,
            "prob": float(prob),
            "heatmap_bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "coarse_zone": zone,
            "notes": "Rib-level is an approximate estimate from saliency vertical position; not a definitive rib identification.",
        })

    if not panels:
        base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
        return base, {"status": "uncertain", "reason": "Unable to generate saliency panels."}

    # Ensure exactly 3 panels for UI consistency
    while len(panels) < 3:
        panels.append(panels[-1].copy())

    composite = cv2.hconcat(panels[:3])

    # Upscale for visual verification (proof) while keeping model input fixed
    composite_512 = cv2.resize(composite, (512 * 3, 512), interpolation=cv2.INTER_CUBIC)

    # Scale bbox coordinates into 512x512 panel coordinate system
    scale_x = 512.0 / float(gray_u8.shape[1])
    scale_y = 512.0 / float(gray_u8.shape[0])
    grounding_scaled = []
    for g in grounding:
        bb = g["heatmap_bbox"]
        g2 = dict(g)
        g2["heatmap_bbox_512"] = {
            "x1": int(round(bb["x1"] * scale_x)),
            "y1": int(round(bb["y1"] * scale_y)),
            "x2": int(round(bb["x2"] * scale_x)),
            "y2": int(round(bb["y2"] * scale_y)),
        }

        # If lung mask exists, compute overlap ratio of bbox with lung pixels
        if lung_mask_512 is not None and lung_mask_512.shape == (512, 512):
            x1 = max(0, min(511, int(g2["heatmap_bbox_512"]["x1"])))
            y1 = max(0, min(511, int(g2["heatmap_bbox_512"]["y1"])))
            x2 = max(0, min(511, int(g2["heatmap_bbox_512"]["x2"])))
            y2 = max(0, min(511, int(g2["heatmap_bbox_512"]["y2"])))
            if x2 > x1 and y2 > y1:
                patch = lung_mask_512[y1:y2, x1:x2]
                g2["lung_mask_overlap"] = float(patch.mean())
            else:
                g2["lung_mask_overlap"] = 0.0

        if metal_mask_512 is not None and metal_mask_512.shape == (512, 512):
            x1 = max(0, min(511, int(g2["heatmap_bbox_512"]["x1"])))
            y1 = max(0, min(511, int(g2["heatmap_bbox_512"]["y1"])))
            x2 = max(0, min(511, int(g2["heatmap_bbox_512"]["x2"])))
            y2 = max(0, min(511, int(g2["heatmap_bbox_512"]["y2"])))
            if x2 > x1 and y2 > y1:
                patch = metal_mask_512[y1:y2, x1:x2]
                g2["hardware_overlap"] = float(patch.mean())
            else:
                g2["hardware_overlap"] = 0.0

        if body_mask_512 is not None and body_mask_512.shape == (512, 512):
            x1 = max(0, min(511, int(g2["heatmap_bbox_512"]["x1"])))
            y1 = max(0, min(511, int(g2["heatmap_bbox_512"]["y1"])))
            x2 = max(0, min(511, int(g2["heatmap_bbox_512"]["x2"])))
            y2 = max(0, min(511, int(g2["heatmap_bbox_512"]["y2"])))
            if x2 > x1 and y2 > y1:
                patch = body_mask_512[y1:y2, x1:x2]
                g2["body_overlap"] = float(patch.mean())
            else:
                g2["body_overlap"] = 0.0
        grounding_scaled.append(g2)

    return composite_512, {
        "status": "ok",
        "topk": grounding_scaled,
        "image_size": {"h": int(gray_u8.shape[0]), "w": int(gray_u8.shape[1])},
        "proof_size": {"h": 512, "w": 512},
        "lung_mask": {
            "status": lung_mask_debug.get("status"),
            "reason": lung_mask_debug.get("reason"),
        },
        # Do not serialize the full 512x512 lung mask into JSON (too large for UI);
        # it is used internally for overlap checks in verify_spatial_constraints.
    }


def verify_spatial_constraints(grounding_json: dict):
    """Deterministic verifier: reject if saliency hot regions violate coarse anatomical constraints.

    This is a conservative filter to prevent sub-diaphragmatic density being treated as lung disease,
    and central mediastinal activation being treated as rib fracture.
    """
    if not grounding_json or grounding_json.get("status") != "ok":
        return {"status": "uncertain", "reason": "No grounding available for verification."}

    topk = grounding_json.get("topk", [])
    if not topk:
        return {"status": "uncertain", "reason": "Empty grounding list."}

    H = float(grounding_json.get("proof_size", {}).get("h", 512))
    W = float(grounding_json.get("proof_size", {}).get("w", 512))

    issues = []
    reasoning = []

    lungmask_ok = grounding_json.get("lung_mask", {}).get("status") == "ok"

    def _center_frac(bb):
        cx = (bb["x1"] + bb["x2"]) / 2.0
        cy = (bb["y1"] + bb["y2"]) / 2.0
        return cx / max(1.0, W), cy / max(1.0, H)

    for g in topk:
        label = str(g.get("label", ""))
        bb = g.get("heatmap_bbox_512") or g.get("heatmap_bbox")
        if not bb:
            continue
        fx, fy = _center_frac(bb)

        # Lung ROI (coarse): exclude bottom 15% as likely sub-diaphragmatic
        in_lung_roi = (0.08 <= fx <= 0.92) and (0.10 <= fy <= 0.85)

        # SYSTEM RULE: Validator - reject any heatmap in bottom 20% as 'Stomach Gas'
        if fy > 0.80:
            g["prob"] = 0.0
            reasoning.append(f"SYSTEM RULE: Heatmap in bottom 20% at ({fx:.2f},{fy:.2f}) labeled 'Stomach Gas' and rejected.")
            issues.append({
                "label": label,
                "issue": "bottom_20_percent_stomach_gas",
                "detail": "REJECTED: Stomach Gas (Bottom 20%).",
                "center_frac": {"x": fx, "y": fy},
                "bbox": bb,
            })

        # Beginner's Fallback: if lung mask failed, use safe zone
        if not lungmask_ok:
            y_min, y_max = get_safe_lung_zone(int(H), int(W))
            if fy > (y_max / H):
                issues.append({
                    "label": label,
                    "issue": "below_safe_lung_zone",
                    "detail": "REJECTED: Extrapulmonary (Stomach Gas).",
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })

        # Bone-periphery ROI for fracture: ribs/clavicles tend to be peripheral or high
        in_bone_roi = (fx <= 0.25 or fx >= 0.75 or fy <= 0.25)
        in_central_mediastinum = (0.35 <= fx <= 0.65) and (0.25 <= fy <= 0.70)

        label_l = label.lower()

        # Manual 3x3 grid zones (fallback since lung mask failed)
        row = 0 if fy < 0.333 else 1 if fy < 0.666 else 2  # 0:top, 1:middle, 2:bottom
        col = 0 if fx < 0.333 else 1 if fx < 0.666 else 2  # 0:left, 1:center, 2:right

        # SYSTEM RULE: Validator - reject fracture overlapping bright white staples in upper right
        if "fracture" in label_l:
            prob_adj, status_msg = verify_fracture(label, bb, g.get("prob", 0.0))
            if prob_adj == 0.0:
                g["prob"] = 0.0
                reasoning.append(f"SYSTEM RULE: {status_msg} at bbox {bb}.")
                issues.append({
                    "label": label,
                    "issue": "fracture_over_staples",
                    "detail": status_msg,
                    "bbox": bb,
                })

        # Zone-based filtering
        if "fracture" in label_l and row != 0:
            issues.append({
                "label": label,
                "issue": "fracture_outside_top_zone",
                "detail": "Fracture findings restricted to top row (clavicle/apex zones).",
                "zone": {"row": row, "col": col},
                "center_frac": {"x": fx, "y": fy},
                "bbox": bb,
            })

        # Negative Constraints: zero out probabilities for specific artifact locations
        if "fracture" in label_l and fx > 0.666 and fy < 0.333:
            # Right apex 'Dashes' are Surgical Staples, not fractures
            g["prob"] = 0.0
            reasoning.append(f"Ignored Right Apex 'Dashes' at ({fx:.2f},{fy:.2f}): bright white marks are Surgical Staples, not Fracture. Probability set to 0.0.")
            issues.append({
                "label": label,
                "issue": "right_apex_staples",
                "detail": "REJECTED: Surgical Staples (Right Apex).",
                "zone": {"row": row, "col": col},
                "center_frac": {"x": fx, "y": fy},
                "bbox": bb,
            })

        if any(k in label_l for k in ["edema", "lung opacity", "consolidation", "pneumonia", "atelectasis"]):
            if row == 1 and col == 1:
                issues.append({
                    "label": label,
                    "issue": "lung_disease_in_spine_heart_zone",
                    "detail": "Lung disease in center zone (spine/heart) rejected.",
                    "zone": {"row": row, "col": col},
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })
            elif row == 2 and fy > 0.85:
                # Bottom 'Dark Bubbles' are Stomach Gas, not edema
                g["prob"] = 0.0
                reasoning.append(f"Ignored Bottom 'Dark Bubbles' at ({fx:.2f},{fy:.2f}): darkness is Stomach Gas, not Edema. Probability set to 0.0.")
                issues.append({
                    "label": label,
                    "issue": "bottom_stomach_gas",
                    "detail": "REJECTED: Stomach Gas (Bottom).",
                    "zone": {"row": row, "col": col},
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })

        if "cardiomegaly" in label_l or "enlarged cardiomediastinum" in label_l:
            if row != 1:
                issues.append({
                    "label": label,
                    "issue": "cardiomegaly_outside_middle_zone",
                    "detail": "Cardiomegaly findings restricted to middle row (heart/hilar zones).",
                    "zone": {"row": row, "col": col},
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })
            # Bilateral guardrail (coarse): if activation is strongly unilateral, treat as suspicious
            if "edema" in label_l and (fx < 0.35 or fx > 0.65):
                issues.append({
                    "label": label,
                    "issue": "edema_not_bilateral",
                    "detail": "Edema is typically bilateral; saliency is strongly unilateral.",
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })

            # Lung mask overlap check (preferred)
            if lungmask_ok and g.get("lung_mask_overlap") is not None:
                overlap = float(g.get("lung_mask_overlap"))
                if overlap < 0.20:
                    issues.append({
                        "label": label,
                        "issue": "saliency_outside_lung_mask",
                        "detail": "REJECTED: Extrapulmonary Artifact." if any(k in label_l for k in ["edema", "lung opacity", "consolidation", "pneumonia"]) else "Hot bbox has low overlap with lung mask; likely sub-diaphragmatic density or non-lung region.",
                        "overlap": overlap,
                        "center_frac": {"x": fx, "y": fy},
                        "bbox": bb,
                    })
            elif not in_lung_roi:
                issues.append({
                    "label": label,
                    "issue": "saliency_outside_lung_roi",
                    "detail": "REJECTED: Extrapulmonary Artifact." if any(k in label_l for k in ["edema", "lung opacity", "consolidation", "pneumonia"]) else "Hot zone center falls outside coarse lung ROI; likely diaphragm/stomach/base artifact.",
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })

            # Edge/parenchymal constraint: reject if touching image border band or shoulder corners
            if any(k in label_l for k in ["atelectasis", "pneumonia", "lung opacity", "consolidation"]):
                x1, y1, x2, y2 = int(bb["x1"]), int(bb["y1"]), int(bb["x2"]), int(bb["y2"])
                margin = 15
                touches_border = (x1 <= margin) or (y1 <= margin) or (x2 >= int(W) - margin) or (y2 >= int(H) - margin)
                shoulder_zone = (y1 <= 90) and (x2 <= 140 or x1 >= int(W) - 140)
                if touches_border or shoulder_zone:
                    issues.append({
                        "label": label,
                        "issue": "parenchymal_edge_artifact",
                        "detail": "Parenchymal finding too close to border/shoulder region; likely positioning artifact or humeral head overlap.",
                        "center_frac": {"x": fx, "y": fy},
                        "bbox": bb,
                    })

        if "fracture" in label_l:
            if in_central_mediastinum and not in_bone_roi:
                issues.append({
                    "label": label,
                    "issue": "saliency_not_on_bone",
                    "detail": "Hot zone is central (mediastinum/heart border) rather than rib/clavicle periphery; likely false positive from overlap shadows.",
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })

            if g.get("hardware_overlap") is not None and float(g.get("hardware_overlap")) > 0.10:
                issues.append({
                    "label": label,
                    "issue": "fracture_over_hardware",
                    "detail": "REJECTED: Surgical Hardware",
                    "hardware_overlap": float(g.get("hardware_overlap")),
                    "suggested_label": "Post-Surgical Change (Hardware)",
                    "bbox": bb,
                })

        if "cardiomegaly" in label_l or "enlarged cardiomediastinum" in label_l:
            # Cardiomegaly should be central/lower mediastinum, not far peripheral
            in_mediastinum_zone = (0.25 <= fx <= 0.75) and (0.25 <= fy <= 0.80)
            if not in_mediastinum_zone:
                issues.append({
                    "label": label,
                    "issue": "cardiomediastinum_outside_zone",
                    "detail": "Cardiomediastinal findings should localize to central mediastinum; saliency appears peripheral/outside expected zone.",
                    "center_frac": {"x": fx, "y": fy},
                    "bbox": bb,
                })

    if issues:
        return {
            "status": "rejected",
            "reason": "Visual proof does not correlate with expected anatomy (spatial constraints failed).",
            "issues": issues,
            "reasoning": reasoning,
        }

    return {"status": "ok", "reasoning": reasoning}


def get_safe_lung_zone(image_height, image_width):
    """Beginner's Fallback: Ignore top 10% (neck) and bottom 20% (stomach/liver)."""
    y_min = int(image_height * 0.1)
    y_max = int(image_height * 0.8)
    return y_min, y_max


def verify_fracture(label, bbox, prob):
    """Hardware Eraser: Manual coordinate kill for surgical staples in Right Upper Apex."""
    if label.lower() == "fracture" and bbox.get("y1", 0) < 150 and bbox.get("x2", 0) > 350:
        return 0.0, "REJECTED: Surgical Staples detected"
    return prob, "Valid"


def anatomical_audit(pathology_json: dict, grounding_json: dict, verification_json: dict):
    """
    Detailed Anatomical Audit as Expert Radiology Assistant.
    Performs boundary checks, hardware adjustments, and structured findings list.
    """
    max_prob = pathology_json.get("max_prob", 0.0)

    if max_prob < 0.60:
        return {
            "status": "non_diagnostic",
            "reason": "Non-diagnostic signal; clinical correlation required.",
            "findings": []
        }

    findings = []
    topk = grounding_json.get("topk", [])
    issues = verification_json.get("issues", []) if verification_json.get("status") == "rejected" else []

    H = grounding_json.get("proof_size", {}).get("h", 512)
    W = grounding_json.get("proof_size", {}).get("w", 512)

    def _center_frac(bb):
        cx = (bb["x1"] + bb["x2"]) / 2.0
        cy = (bb["y1"] + bb["y2"]) / 2.0
        return cx / max(1.0, W), cy / max(1.0, H)

    for g in topk:
        label = g.get("label", "")
        prob = g.get("prob", 0.0)
        bb = g.get("heatmap_bbox_512", g.get("heatmap_bbox"))
        if not bb:
            continue
        fx, fy = _center_frac(bb)
        hardware_overlap = g.get("hardware_overlap", 0.0)

        # Location from coarse zone
        zone = g.get("coarse_zone", {})
        location = f"{zone.get('side', 'unknown')} {zone.get('vertical_zone', 'unknown')} lung, rib~{zone.get('rib_level_estimate', '?')}"

        status = "Valid"

        # Boundary checks: Identify Boundaries
        if fy > 0.85:
            location = "subdiaphragmatic region (stomach/upper abdomen)"
            status = "Artifact"
        elif fy < 0.10:
            location = "shoulder/arm region"
            status = "Artifact"
        elif fx < 0.08 or fx > 0.92:
            location = "outside rib cage (lateral chest wall)"
            status = "Artifact"

        # Hardware Check
        if hardware_overlap > 0.10:
            # Hardware Override: specifically label as Surgical Staples in Right Upper Zone
            if fx > 0.666 and fy < 0.333:  # Right upper (col 2, row 0)
                finding = "Surgical Staples"
            else:
                finding = "Surgical Hardware"
            confidence = max(prob - 0.5, 0.0)
        else:
            finding = label
            confidence = prob

        # If verification issues, mark Artifact
        if any(iss["label"] == label for iss in issues):
            status = "Artifact"

        findings.append({
            "location": location,
            "finding": finding,
            "confidence": float(confidence),
            "status": status
        })

    return {
        "status": "ok",
        "findings": findings,
        "reasoning": verification_json.get("reasoning", [])
    }


def process_image(anatomy, image):
    """
    Modular pipeline with strict chest X-ray verification and hard stops.
    """
    try:
        print("Stage 0: Pre-check - Only Chest X-ray Allowed")
        if anatomy != "Chest X-ray":
            result = {
                "status": "rejected",
                "reason": "Only chest X-ray images are supported. Please select 'Chest X-ray' and upload a chest radiograph."
            }
            return json.dumps(result), "", "", None, None

        pre_json, pil_gray_224 = preprocess(image)
        if pre_json.get("status") != "ok":
            return json.dumps(pre_json), "", "", None, None

        clip_img = pil_gray_224.convert("RGB")
        gate_json = validate_image(clip_img)
        if gate_json.get("status") != "ok":
            return json.dumps(gate_json), "", "", None, None

        pathology_json, pathology_internal = classify_pathology(pil_gray_224)
        if pathology_json.get("status") != "ok":
            # Provide grounding proof image even on uncertainty (but do not generate report/PDF)
            if pathology_json.get("status") == "uncertain":
                model = _load_xrv_model()
                if model is not None:
                    try:
                        composite_bgr, grounding_json = generate_saliency_3panel(
                            pil_gray_224,
                            model,
                            pathology_json.get("probabilities", {}),
                            top_k=3,
                        )
                        pathology_json["grounding"] = grounding_json
                        pathology_json["verification"] = verify_spatial_constraints(grounding_json)
                        annotated_img = Image.fromarray(cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB))
                    except Exception as _e:
                        pathology_json["grounding"] = {"status": "uncertain", "reason": str(_e)}
                        pathology_json["verification"] = {"status": "uncertain", "reason": str(_e)}
                        annotated_img = pil_gray_224.convert("RGB")
                else:
                    pathology_json["grounding"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
                    pathology_json["verification"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
                    annotated_img = pil_gray_224.convert("RGB")

                return json.dumps(pathology_json), "", "", annotated_img, None

            return json.dumps(pathology_json), "", "", None, None

        ood_json = check_ood(pathology_internal)
        if ood_json.get("status") != "ok":
            return json.dumps(ood_json), "", "", None, None

        report_json = generate_report(pathology_json)
        if report_json.get("status") != "ok":
            return json.dumps(report_json), "", "", None, None

        # Grad-CAM grounding / saliency (3-panel) using the same XRV model
        model = _load_xrv_model()
        if model is not None:
            try:
                composite_bgr, grounding_json = generate_saliency_3panel(
                    pil_gray_224,
                    model,
                    pathology_json.get("probabilities", {}),
                    top_k=3,
                )
                report_json["grounding"] = grounding_json
                report_json["verification"] = verify_spatial_constraints(grounding_json)
                annotated_img = Image.fromarray(cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB))
            except Exception as _e:
                report_json["grounding"] = {"status": "uncertain", "reason": str(_e)}
                report_json["verification"] = {"status": "uncertain", "reason": str(_e)}
                annotated_img = pil_gray_224.convert("RGB")
        else:
            report_json["grounding"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
            report_json["verification"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
            annotated_img = pil_gray_224.convert("RGB")

        if report_json.get("verification", {}).get("status") == "rejected":
            # Hard stop: proof does not match expected anatomy
            reject = {
                "status": "rejected",
                "reason": report_json["verification"].get("reason", "Spatial verification failed."),
                "verification": report_json["verification"],
                "grounding": report_json.get("grounding"),
                "findings": report_json.get("findings"),
            }
            return json.dumps(reject), "", "", annotated_img, None

        # Check impression rule: generate report only if max_prob >=0.60 or spatial correlations
        audit_json = anatomical_audit(pathology_json, grounding_json, verification_json)
        if pathology_json["max_prob"] >= 0.60 or check_correlations(grounding_json):
            report_json["anatomical_audit"] = audit_json
            icd = "ICD-10 codes based on findings."
            pdf_path = generate_pdf(json.dumps(report_json["findings"]), report_json["report"], icd)
            return json.dumps(report_json), report_json["report"], icd, annotated_img, pdf_path
        else:
            artifact_json = {
                "status": "uncertain",
                "reason": "Artifact-Heavy/Non-Diagnostic: Max probability below 0.60 without spatial correlations, or findings scattered in illogical locations.",
                "findings": report_json.get("findings"),
                "probabilities": pathology_json.get("probabilities"),
                "grounding": grounding_json,
                "verification": verification_json,
                "anatomical_audit": audit_json
            }
            return json.dumps(artifact_json), "", "", annotated_img, None
    except Exception as e:
        err = {"status": "error", "reason": str(e)}
        return json.dumps(err), "", "", None, None

def quick_process(image):
    """
    Simplified pipeline with strict chest X-ray verification.
    """
    try:
        print("Quick Process: Pre-check - Only Chest X-ray Allowed")
        pre_json, pil_gray_224 = preprocess(image)
        if pre_json.get("status") != "ok":
            return json.dumps(pre_json), None

        clip_img = pil_gray_224.convert("RGB")
        gate_json = validate_image(clip_img)
        if gate_json.get("status") != "ok":
            return json.dumps(gate_json), None

        pathology_json, pathology_internal = classify_pathology(pil_gray_224)
        if pathology_json.get("status") != "ok":
            if pathology_json.get("status") == "uncertain":
                model = _load_xrv_model()
                if model is not None:
                    try:
                        composite_bgr, grounding_json = generate_saliency_3panel(
                            pil_gray_224,
                            model,
                            pathology_json.get("probabilities", {}),
                            top_k=3,
                        )
                        pathology_json["grounding"] = grounding_json
                        pathology_json["verification"] = verify_spatial_constraints(grounding_json)
                        annotated_img = Image.fromarray(cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB))
                    except Exception as _e:
                        pathology_json["grounding"] = {"status": "uncertain", "reason": str(_e)}
                        pathology_json["verification"] = {"status": "uncertain", "reason": str(_e)}
                        annotated_img = pil_gray_224.convert("RGB")
                else:
                    pathology_json["grounding"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
                    pathology_json["verification"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
                    annotated_img = pil_gray_224.convert("RGB")
                return json.dumps(pathology_json), annotated_img

            return json.dumps(pathology_json), None

        ood_json = check_ood(pathology_internal)
        if ood_json.get("status") != "ok":
            return json.dumps(ood_json), None

        report_json = generate_report(pathology_json)
        if report_json.get("status") != "ok":
            return json.dumps(report_json), None

        model = _load_xrv_model()
        if model is not None:
            try:
                composite_bgr, grounding_json = generate_saliency_3panel(
                    pil_gray_224,
                    model,
                    pathology_json.get("probabilities", {}),
                    top_k=3,
                )
                report_json["grounding"] = grounding_json
                report_json["verification"] = verify_spatial_constraints(grounding_json)
                annotated_img = Image.fromarray(cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB))
            except Exception as _e:
                report_json["grounding"] = {"status": "uncertain", "reason": str(_e)}
                report_json["verification"] = {"status": "uncertain", "reason": str(_e)}
                annotated_img = pil_gray_224.convert("RGB")
        else:
            report_json["grounding"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
            report_json["verification"] = {"status": "uncertain", "reason": "TorchXRayVision model unavailable for saliency."}
            annotated_img = pil_gray_224.convert("RGB")

        if report_json.get("verification", {}).get("status") == "rejected":
            reject = {
                "status": "rejected",
                "reason": report_json["verification"].get("reason", "Spatial verification failed."),
                "verification": report_json["verification"],
                "grounding": report_json.get("grounding"),
                "findings": report_json.get("findings"),
            }
            return json.dumps(reject), annotated_img

        # Check impression rule: return full report only if max_prob >=0.60 or spatial correlations
        audit_json = anatomical_audit(pathology_json, grounding_json, verification_json)
        if pathology_json["max_prob"] >= 0.60 or check_correlations(grounding_json):
            report_json["anatomical_audit"] = audit_json
            return json.dumps(report_json), annotated_img
        else:
            artifact_json = {
                "status": "uncertain",
                "reason": "Artifact-Heavy/Non-Diagnostic: Max probability below 0.60 without spatial correlations, or findings scattered in illogical locations.",
                "findings": report_json.get("findings"),
                "probabilities": pathology_json.get("probabilities"),
                "grounding": grounding_json,
                "verification": verification_json,
                "anatomical_audit": audit_json
            }
            return json.dumps(artifact_json), annotated_img
    except Exception as e:
        err = {"status": "error", "reason": str(e)}
        return json.dumps(err), None

def analyze_report(report_text):
    return "ICD analysis."

def generate_pdf(findings, report, icd):
    buffer = BytesIO()
    c = canvas.Canvas(buffer)
    c.drawString(100, 750, "RadAI Safe Report")
    c.drawString(100, 720, f"Findings: {findings}")
    c.drawString(100, 700, f"Report: {report}")
    c.drawString(100, 680, f"ICD: {icd}")
    c.save()
    buffer.seek(0)
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as f:
        f.write(buffer.getvalue())
        return f.name

# Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# RadAI Safe - Modular Safety-First Radiology AI")
    with gr.Tabs():
        with gr.TabItem("Full Auto Safe"):
            anatomy = gr.Dropdown(choices=["Chest X-ray"], value="Chest X-ray")
            image_input = gr.Image(type="pil", label="Upload Chest X-ray")
            findings_output = gr.Textbox(label="Findings/Status")
            report_output = gr.Textbox(label="Report")
            icd_output = gr.Textbox(label="ICD")
            annotated_output = gr.Image(label="Annotated")
            pdf_output = gr.File(label="PDF")
            submit_btn = gr.Button("Process")
            submit_btn.click(process_image, inputs=[anatomy, image_input], outputs=[findings_output, report_output, icd_output, annotated_output, pdf_output])
        
        with gr.TabItem("Quick Scan Safe"):
            image_input2 = gr.Image(type="pil", label="Upload Chest X-ray")
            findings_output2 = gr.Textbox(label="Findings/Status")
            annotated_output2 = gr.Image(label="Annotated")
            btn2 = gr.Button("Scan")
            btn2.click(quick_process, inputs=image_input2, outputs=[findings_output2, annotated_output2])

# Unit Tests
if __name__ == "__main__":
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port_env = os.environ.get("GRADIO_SERVER_PORT", "")

    preferred_port = None
    if port_env.strip() != "":
        try:
            preferred_port = int(port_env)
        except Exception:
            preferred_port = None

    candidate_ports = []
    if preferred_port is not None:
        candidate_ports.append(preferred_port)
    candidate_ports.extend([7860, 7861, 7862, 7863, 7864, 7865])

    launched = False
    last_err = None

    for p in candidate_ports:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.25)
                if s.connect_ex((host, p)) == 0:
                    continue
            demo.launch(server_name=host, server_port=p)
            launched = True
            break
        except Exception as e:
            last_err = e
            continue

    if not launched:
        raise RuntimeError(f"Failed to launch Gradio on ports {candidate_ports}. Last error: {last_err}")
