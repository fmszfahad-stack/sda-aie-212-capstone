"""Resume the existing Drive audit and record explicit annotation decisions."""
import io
import json
import html
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from src.data import (apply_review, augmentation_hashes, filename_family, group_and_split,
                      load_rgb, materialize, parse_polygons, read_csv, related_pairs,
                      sha256, verify_release, write_csv)


def load_existing_audit(home):
    home = Path(home)
    root = home/"data"/"converted-potdet-v2-yolo"
    audit = home/"artifacts"/"audit-v2"
    summary = json.loads((audit/"source-summary.json").read_text())
    rows = read_csv(audit/"source-audit.csv")
    archive = home/"data"/"potdet-v2-import.zip"
    if sha256(archive) != summary["archive_sha256"]:
        raise ValueError("The saved archive does not match the audit")
    if dict(Counter(row["original_split"] for row in rows)) != summary["published_folder_counts"]:
        raise ValueError("Saved audit rows do not match summary")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs in saved audit")
    for row in rows:
        if not (root/row["relative_path"]).is_file():
            raise FileNotFoundError(root/row["relative_path"])
    return root, audit, rows, summary


def save_review(path, rows):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    write_csv(temporary, rows)
    temporary.replace(path)


def prepare_review(root, audit, rows, distance=5):
    """Use the persisted audit; add only new augmentation and priority checks."""
    audit = Path(audit)
    audit_hash = sha256(audit/"source-audit.csv")
    cache = audit/"capstone-fingerprints.json"
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    if saved.get("audit_sha256") == audit_hash and set(saved["fingerprints"]) == {r["image_id"] for r in rows}:
        fingerprints = saved["fingerprints"]
    else:
        fingerprints = {}
        for index, row in enumerate(rows, 1):
            try:
                fingerprints[row["image_id"]] = augmentation_hashes(root, row)
            except OSError:
                if row["annotation_status"] != "malformed":
                    raise
                fingerprints[row["image_id"]] = []
            if index % 100 == 0:
                print(f"Checked augmented-image fingerprints: {index}/{len(rows)}")
        temp = cache.with_suffix(".tmp")
        temp.write_text(json.dumps({"audit_sha256": audit_hash, "fingerprints": fingerprints}))
        temp.replace(cache)
    pairs = related_pairs(rows, distance, fingerprints)
    if pairs:
        write_csv(audit/"capstone-related-pairs.csv", pairs)
    flags = defaultdict(set)
    by_id = {r["image_id"]:r for r in rows}
    for pair in pairs:
        label = pair["reason"] + (" across original splits" if pair["cross_original_split"] else "")
        flags[pair["left"]].add(label)
        flags[pair["right"]].add(label)
        if pair["reason"] == "exact" and by_id[pair["left"]]["label_sha256"] != by_id[pair["right"]]["label_sha256"]:
            flags[pair["left"]].add(f"exact label conflict with {pair['right']}")
            flags[pair["right"]].add(f"exact label conflict with {pair['left']}")
    queue = []
    for row in rows:
        reasons = flags[row["image_id"]]
        status = row["annotation_status"]
        if status != "valid_polygon":
            reasons.add(status)
        else:
            polygons = parse_polygons((Path(root)/row["label_path"]).read_text(),
                                      (int(row["width"]), int(row["height"])))
            for polygon in polygons:
                xs, ys = zip(*polygon)
                area = (max(xs)-min(xs))*(max(ys)-min(ys))
                if area < .005 or area > .65:
                    reasons.add("unusual mask size")
                if min(xs+ys) <= .01 or max(xs+ys) >= .99:
                    reasons.add("boundary-touching mask")
            if len(polygons) > 1:
                reasons.add("multiple outlines")
        priority = 3 if status != "valid_polygon" or any("exact" in x for x in reasons) else (
            2 if any("mask" in x or "perceptual" in x for x in reasons) else
            1 if reasons else 0)
        queue.append(dict(row, priority=priority, flags="; ".join(sorted(reasons)),
                          family=filename_family(row["relative_path"])))
    queue.sort(key=lambda row: (-row["priority"], row["family"], row["image_id"]))
    write_csv(audit/"capstone-review-queue.csv", queue)
    progress = audit/"capstone-review-progress.csv"
    if not progress.exists():
        original = audit/"review-completed.csv"
        if not original.exists():
            original = audit/"review.csv"
        save_review(progress, read_csv(original))
    if {r["image_id"] for r in read_csv(progress)} != {r["image_id"] for r in rows}:
        raise ValueError("Review IDs differ from saved audit")
    print(f"{len(rows)} audited files; {len({r['family'] for r in queue})} filename families; "
          f"{len(pairs)} related pairs. Original files and review.csv retained.")
    return queue, progress, fingerprints


def preview(root, row):
    """Render an original-resolution polygon overlay, then resize for the reviewer."""
    try:
        photo = load_rgb(Path(root)/row["relative_path"])
        if row["annotation_status"] == "valid_polygon":
            polygons = parse_polygons((Path(root)/row["label_path"]).read_text(), photo.size)
            draw = ImageDraw.Draw(photo)
            for polygon in polygons:
                points = [(x*(photo.width-1), y*(photo.height-1)) for x,y in polygon]
                draw.line(points+[points[0]], fill="#ffcc33", width=max(2,photo.width//180))
        photo.thumbnail((430, 430))
    except (OSError, ValueError):
        photo = Image.new("RGB", (430, 170), "#fafafa")
        ImageDraw.Draw(photo).text((15,70), "Cannot decode or draw annotation", fill="black")
    stream = io.BytesIO()
    photo.save(stream, format="JPEG", quality=88)
    return stream.getvalue()


def show_review(root, queue, progress, page_size=12):
    """In Colab, explicitly approve the displayed masks and persist decisions per page."""
    import ipywidgets as w
    from IPython.display import display
    decisions = {r["image_id"]: r for r in read_csv(progress)}
    pending = [i for i,r in enumerate(queue) if not decisions[r["image_id"]]["decision"]]
    page = (pending[0]//page_size if pending else 0)
    content = w.VBox()
    status = w.HTML()
    back, next_button, save = (w.Button(description=name) for name in ("Previous", "Next", "Save decisions"))
    batch = w.Button(description="Accept pending valid masks on this page", layout=w.Layout(width="auto"))
    confirmed = w.Checkbox(description="I inspected every pending valid mask on this page.", value=False,
                           indent=False, layout=w.Layout(width="auto"))
    state = {"page": page, "controls": []}

    def render():
        start = state["page"] * page_size
        cards, controls = [], []
        for row in queue[start:start+page_size]:
            current = decisions[row["image_id"]]
            opts = [("Pending review",""), ("Exclude","exclude")]
            if row["annotation_status"] == "valid_polygon":
                opts.append(("Correct pothole outline","positive"))
            elif row["annotation_status"] in ("empty_label","missing_label"):
                opts.append(("Verified no visible pothole","negative"))
            decision = w.Dropdown(options=opts, value=current["decision"], layout=w.Layout(width="100%"))
            note = w.Text(value=current.get("notes",""), placeholder="Reason required for exclusion", layout=w.Layout(width="100%"))
            scene = w.Text(value=current.get("source_group",""), placeholder="Optional known scene ID", layout=w.Layout(width="100%"))
            cards.append(w.VBox([w.Image(value=preview(root,row), format="jpeg", width=300),
                w.HTML(value=f"<small>{html.escape(row['relative_path'].split('/')[-1])}<br>{html.escape(row['image_id'])}</small>"),
                w.HTML(value=f"<small>{html.escape(row['flags'] or 'No automated priority flag')}</small>"),
                decision,note,scene]))
            controls.append((row,decision,note,scene))
        state["controls"] = controls
        content.children = (w.GridBox(cards, layout=w.Layout(grid_template_columns="repeat(3, minmax(0, 1fr))",
                                                             grid_gap="14px")),)
        confirmed.value = False
        back.disabled = start == 0
        next_button.disabled = start+page_size >= len(queue)
        remaining = sum(not decisions[r["image_id"]]["decision"] for r in queue)
        status.value = f"<b>Page {state['page']+1}/{(len(queue)+page_size-1)//page_size}</b> · {remaining} pending · {len(queue)} total"

    def persist():
        updated = []
        try:
            for row, choice, note, scene in state["controls"]:
                entry = dict(decisions[row["image_id"]], decision=choice.value,
                             notes=note.value, source_group=scene.value)
                if entry["decision"]:
                    apply_review([row],[entry])
                updated.append(entry)
        except ValueError as error:
            status.value = str(error)
            return False
        for entry in updated:
            decisions[entry["image_id"]] = entry
        save_review(progress, list(decisions.values()))
        return True

    def approve_page(_):
        if not confirmed.value:
            status.value = "Inspect the visible masks and check the confirmation box first."
            return
        for row, choice, _, _ in state["controls"]:
            if (row["annotation_status"] == "valid_polygon" and choice.value == ""
                    and "exact label conflict" not in row["flags"]):
                choice.value = "positive"
        if persist():
            render()

    def move(delta):
        if persist():
            state["page"] += delta
            render()

    def save_page(_):
        if persist():
            render()

    batch.on_click(approve_page)
    back.on_click(lambda _: move(-1))
    next_button.on_click(lambda _: move(1))
    save.on_click(save_page)
    display(w.VBox([status,content,confirmed,w.HBox([batch,save,back,next_button])]))
    render()


def _sample_plan(rows, progress, fingerprints, seed=212, distance=5):
    """Choose a stable sample from the proposed group-aware split, before review."""
    decisions = {r["image_id"]: r for r in read_csv(progress)}
    if set(decisions) != {r["image_id"] for r in rows}:
        raise ValueError("Review IDs differ from audit")
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[row["sha256"]].append(row)
    conflicts = {r["image_id"] for group in by_hash.values()
                 if len({r["label_sha256"] for r in group}) > 1 for r in group}
    provisional = []
    seen = set()
    for row in rows:
        candidate = dict(row, source_group=decisions[row["image_id"]].get("source_group","").strip())
        # Temporary representative only for planning; no review decision is saved.
        eligible = row["annotation_status"] == "valid_polygon" and row["sha256"] not in seen
        candidate.update(decision="positive" if eligible else "exclude",
                         class_label="pothole_present" if eligible else "", notes="Provisional split planning")
        if eligible:
            seen.add(row["sha256"])
        provisional.append(candidate)
    planned, _, _ = group_and_split(provisional, seed, distance, fingerprints)
    group_split = {r["group_id"]:r["split"] for r in planned if r["split"]}
    assignments = {r["image_id"]:group_split.get(r["group_id"],"") for r in planned}
    rng = random.Random(seed)
    selected = set(conflicts)
    for split, count in (("train",10),("val",7),("test",7)):
        groups = defaultdict(list)
        for row in planned:
            if row["split"] == split and row["image_id"] not in conflicts:
                groups[row["group_id"]].append(row)
        keys = sorted(groups)
        rng.shuffle(keys)
        picks = []
        for key in keys:
            candidates = sorted(groups[key],key=lambda r:r["image_id"])
            rng.shuffle(candidates)
            picks.append(candidates.pop())
            groups[key] = candidates
        remaining = [r for key in keys for r in groups[key]]
        rng.shuffle(remaining)
        selected.update(r["image_id"] for r in (picks+remaining)[:count])
    return selected, conflicts, assignments


def sampled_review_queue(rows, queue, progress, fingerprints, seed=212, distance=5):
    selected, conflicts, assignments = _sample_plan(rows,progress,fingerprints,seed,distance)
    result = [dict(r, flags=f"{'REQUIRED exact conflict' if r['image_id'] in conflicts else 'Sample'} | "
                            f"planned {assignments[r['image_id']] or 'excluded'} | {r.get('flags','')}")
              for r in queue if r["image_id"] in selected]
    result.sort(key=lambda r:(r["image_id"] not in conflicts, r.get("family",""),r["image_id"]))
    print(f"Review {len(result)} selected images (including {len(conflicts)} conflict images).")
    return result


def plan_release(rows, progress, fingerprints, seed=212, distance=5):
    selected, conflicts, assignments = _sample_plan(rows,progress,fingerprints,seed,distance)
    decisions = {r["image_id"]:r for r in read_csv(progress)}
    pending = [i for i in sorted(selected) if not decisions[i]["decision"].strip()]
    if pending:
        raise ValueError(f"Unreviewed required sample images: {len(pending)}. Finish the sample review.")
    approved = []
    for row in rows:
        decision = decisions[row["image_id"]]
        if decision["decision"].strip():
            item = apply_review([row],[decision])[0]
            item["review_status"] = "manually_reviewed"
        elif row["annotation_status"] == "valid_polygon":
            item = dict(row, decision="positive", class_label="pothole_present",
                        source_group=decision.get("source_group","").strip(),
                        review_status="structural_only", notes="Structurally valid; not manually reviewed")
        else:
            item = dict(row, decision="exclude", class_label="",
                        source_group=decision.get("source_group","").strip(),
                        review_status="not_manually_reviewed",notes="Unverified empty, missing or malformed annotation")
        approved.append(item)
    assigned, pairs, rebuilt = group_and_split(approved,seed,distance,fingerprints)
    # Keep the pre-review group allocation so the sampled evaluation labels remain
    # in the evaluation split after exclusions. Grouping is recomputed as a check.
    for row in assigned:
        if row["split"]:
            row["split"] = assignments[row["image_id"]]
        if row["review_status"] == "structural_only" and row["split"]:
            row["decision"] = "structural_only"
    split_by_id = {r["image_id"]:r["split"] for r in assigned}
    if any(split_by_id[p["left"]] and split_by_id[p["right"]] and
           split_by_id[p["left"]] != split_by_id[p["right"]] for p in pairs):
        raise ValueError("Related image crosses the planned split")
    for split in ("val","test"):
        checked = [r for r in assigned if r["split"] == split and r["review_status"] == "manually_reviewed"]
        print(f"{split}: {len(checked)} manually checked retained images")
        if not checked:
            raise ValueError(f"No retained manually reviewed {split} examples; review additional examples.")
    print("Review status:",dict(Counter(r["review_status"] for r in assigned)))
    return assigned, pairs, rebuilt


def freeze_release(root, audit, release, rows, pairs, rebuilt, summary, seed=212):
    release = Path(release)
    if release.exists():
        info = verify_release(release)
        if (info["source_audit_sha256"] != sha256(Path(audit)/"source-audit.csv")
                or info["review_sha256"] != sha256(Path(audit)/"capstone-review-progress.csv")):
            raise ValueError("The frozen review has changed. Choose a new named release.")
        return info
    audit = Path(audit)
    if pairs:
        write_csv(audit/"capstone-final-related-pairs.csv", pairs)
    metadata = dict(source=summary["dataset_source"], source_version=summary["source_version"],
                    source_archive_sha256=summary["archive_sha256"],
                    source_audit_sha256=sha256(audit/"source-audit.csv"),
                    review_sha256=sha256(audit/"capstone-review-progress.csv"),
                    seed=seed, group_aware_rebuild=rebuilt, related_pair_count=len(pairs),
                    review_status_counts=dict(Counter(r.get("review_status","unknown") for r in rows)),
                    manually_reviewed_by_split=dict(Counter(r["split"] for r in rows
                        if r.get("review_status")=="manually_reviewed" and r["split"])))
    materialize(root, rows, release, metadata)
    return verify_release(release)
