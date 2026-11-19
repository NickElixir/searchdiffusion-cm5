"""Pure, model-free COCO result preparation primitives, not an evaluator."""
import math


def validate_images(images):
    """Check COCO image identities and dimensions without examining labels."""
    found = {}
    for row in images:
        ident = row.get("id")
        width, height = row.get("width"), row.get("height")
        if type(ident) is not int or ident < 0 or ident in found:
            raise ValueError("invalid or duplicate image id")
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError("invalid image dimensions")
        found[ident] = (width, height)
    return found


def category_map(model_names, categories):
    """Map contiguous model index to sparse annotation ID by exact name."""
    if not isinstance(model_names, list) or not model_names:
        raise ValueError("model names required")
    if any(not isinstance(x, str) or not x for x in model_names) or len(set(model_names)) != len(model_names):
        raise ValueError("invalid model names")
    by_name, seen_ids = {}, set()
    for row in categories:
        ident, name = row.get("id"), row.get("name")
        if type(ident) is not int or ident <= 0 or not isinstance(name, str) or not name:
            raise ValueError("invalid category")
        if ident in seen_ids or name in by_name:
            raise ValueError("duplicate category")
        seen_ids.add(ident)
        by_name[name] = ident
    if set(model_names) != set(by_name):
        raise ValueError("model/annotation category names differ")
    return {i: by_name[name] for i, name in enumerate(model_names)}


def reject_split_leakage(calibration, evaluation):
    """IDs refer to the same source namespace; callers must also compare hashes."""
    if set(calibration) & set(evaluation):
        raise ValueError("calibration/evaluation image ID overlap")


def detection_to_coco(image_id, class_id, score, xyxy, images, categories):
    """Validate, clip native coordinates, and convert one detection to COCO."""
    if type(image_id) is not int or image_id not in images:
        raise ValueError("unknown image id")
    if type(class_id) is not int or class_id not in categories:
        raise ValueError("unknown class id")
    if len(xyxy) != 4:
        raise ValueError("invalid bounding box")
    try:
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        confidence = float(score)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("non-numeric detection") from exc
    if not all(math.isfinite(x) for x in (x1, y1, x2, y2, confidence)):
        raise ValueError("nonfinite detection")
    if x2 <= x1 or y2 <= y1 or not 0 <= confidence <= 1:
        raise ValueError("invalid box or score")
    width, height = images[image_id]
    x1, x2 = max(0., min(float(width), x1)), max(0., min(float(width), x2))
    y1, y2 = max(0., min(float(height), y1)), max(0., min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("empty box after clipping")
    return {"image_id": image_id, "category_id": categories[class_id],
            "bbox": [x1, y1, x2-x1, y2-y1], "score": confidence}


def convert_detections(image_id, rows, images, categories):
    """Convert a list, including an empty list; never accesses ground truth."""
    return [detection_to_coco(image_id, c, score, box, images, categories)
            for box, score, c in rows]
