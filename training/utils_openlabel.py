import json
import os
from datetime import datetime


def load_openlabel(openlabel_path: str):
    """
    Minimal OpenLABEL loader that returns:
        frames_dict: {frame_idx: [[cx, cy, w, h, ang, oid], ...]}
        traj_map:    {oid: [(frame, cx, cy), ...]}
        fmin, fmax   (first and last frame with data)

    This version follows exactly the logic of the user's working example.
    """

    with open(openlabel_path, "r", encoding="utf-8") as f:
        label = json.load(f)

    ol = label.get("openlabel", {})
    objects_meta = ol.get("objects", {})
    frames = ol.get("frames", {})

    # Object type mapping
    id_to_type = {
        oid: meta.get("type", "")
        for oid, meta in objects_meta.items()
    }

    frames_dict = {}
    traj_map = {}

    for fkey, fval in frames.items():
        # Convert frame key to integer, skip invalid
        try:
            fr = int(fkey)
        except Exception:
            continue

        objs = fval.get("objects", {})
        rows = []

        for oid, oval in objs.items():

            # Keep only "car" objects
            if id_to_type.get(oid, "").lower() != "car":
                continue

            od = oval.get("object_data", {})
            rb_list = od.get("rbbox", [])

            shape = None
            for ent in rb_list:
                if ent.get("name") == "shape":
                    shape = ent.get("val")
                    break

            # Basic shape validation: must have [cx,cy,w,h,ang,...]
            if not shape or len(shape) < 5:
                continue

            cx, cy, w, h, ang = map(float, shape[:5])
            oid_int = int(oid)

            # Frame entry: [cx, cy, w, h, ang, oid]
            rows.append([cx, cy, w, h, ang, oid_int])

            # Trajectory map entry
            traj_map.setdefault(oid_int, []).append((fr, cx, cy))

        if rows:
            frames_dict[fr] = rows

    # Determine min/max frames
    frame_ids = sorted(frames_dict.keys())
    if frame_ids:
        fmin = frame_ids[0]
        fmax = frame_ids[-1]
    else:
        fmin = fmax = 0

    return frames_dict, traj_map, fmin, fmax


def save_openlabel_cleaned(src_json_path: str,
                           frames_clean: dict,
                           out_suffix: str = "_clean.json",
                           out_dir: str = "cleaned") -> str:
    """
    Save a cleaned OpenLABEL JSON into 'out_dir' without changing
    the structure that load_openlabel() expects. Only modifies:
        - openlabel.frames[*].objects[*]  (drop invalid cars)
        - openlabel.objects               (remove objects not present)

    frames_clean = {frame_idx: [[cx,cy,w,h,ang,oid], ...]}
    """

    # ensure output folder
    os.makedirs(out_dir, exist_ok=True)

    # load original schema
    with open(src_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ol = data.get("openlabel", {})
    objects_meta = ol.get("objects", {})
    frames_in = ol.get("frames", {})

    # determine valid OIDs from cleaned frames
    cleaned_oids = set()
    for rows in frames_clean.values():
        for cx, cy, w, h, ang, oid in rows:
            cleaned_oids.add(str(int(oid)))

    # rebuild objects list: keep only cleaned oids
    objects_out = {
        oid: {
            "name": meta.get("name", f"Object-{oid}"),
            "type": "Car",
            "ontology_uid": str(meta.get("ontology_uid", "0"))
        }
        for oid, meta in objects_meta.items()
        if oid in cleaned_oids
    }

    # rebuild frames structure faithfully
    frames_out = {}
    for fr_key, fr_val in frames_in.items():
        fr = int(fr_key)
        new_objs = {}

        # copy only oids present in cleaned frames
        cleaned_rows = frames_clean.get(fr, [])
        for row in cleaned_rows:
            cx, cy, w, h, ang, oid = row
            oid_str = str(int(oid))

            new_objs[oid_str] = {
                "object_data": {
                    "rbbox": [
                        {
                            "name": "shape",
                            "val": [
                                float(cx), float(cy),
                                float(w), float(h),
                                float(ang)
                            ]
                        }
                    ]
                }
            }

        # keep frame only if not empty
        if new_objs:
            frames_out[fr_key] = {"objects": new_objs}

    # metadata preserved exactly
    meta_out = ol.get("metadata", {})
    meta_out["annotator"] = "cleaned_openlabel"
    meta_out["comment"] = f"Cleaned on {datetime.utcnow().isoformat()}Z"

    out = {
        "openlabel": {
            "metadata": meta_out,
            "objects": objects_out,
            "actions": ol.get("actions", {}),
            "relations": ol.get("relations", {}),
            "frames": frames_out
        }
    }

    base = os.path.basename(src_json_path).replace(".json", out_suffix)
    out_path = os.path.join(out_dir, base)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    return out_path