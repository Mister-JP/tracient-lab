"""Private S1 development diagnostic. Frozen local COCO detectors, no downloads."""

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
import time
from zipfile import ZipFile

# The private manifest digest and illustrated cases are withheld. See docs/replay.md.
SAMPLE = None
EXAMPLES = None
WEIGHTS = {
    "mobilenet_v3_large_fpn": (
        "fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533",
    ),
    "resnet50_fpn_v2": (
        "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
        "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf",
    ),
}
# Only strict category correspondences. Bike is a composite rider class.
CATEGORIES = ["Bus", "Bike", "Car", "Pedestrian", "Truck"]
COCO = {1: "Pedestrian", 3: "Car", 6: "Bus", 8: "Truck"}
FRAMES = (10, 60, 110, 160, 210)
FISH = {
    "A": (24, 74, 124, 173, 223, 275, 325, 375),
    "N": (76, 228, 381, 533, 686, 838, 994, 1146),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def box(xyxy):
    x, y, u, v = xyxy
    require(all(map(isfinite, xyxy)) and 0 <= x < u and 0 <= y < v, "invalid box")
    return xyxy


def label(ident, name, xywh, **fields):
    x, y, w, h = xywh
    return dict(id=ident, category=name, box=box([x, y, x + w, y + h]), **fields)


def muvi(rows, frame):
    # The observed nine-field layout differs from documentation section 1.3.
    out = []
    for line in rows:
        n, ident, x, y, w, h, *tail = line.split()
        if int(n) == frame:
            require(len(tail) == 3, "unexpected MuVi format")
            out.append(
                label(
                    int(ident),
                    "Pedestrian",
                    list(map(float, (x, y, w, h))),
                    raw_tail=list(map(float, tail)),
                )
            )
    return out


def check_labels(labels):
    require(len(labels) == len({r["id"] for r in labels}), "duplicate identifier")
    require(len(labels) == len({tuple(r["box"]) for r in labels}), "duplicate box")


def inputs(data):
    require(SAMPLE, "unconfigured vision sample")
    from PIL import Image

    frames = []
    pixels = set()

    def add(group, path, labels, **meta):
        check_labels(labels)
        with Image.open(path) as im:
            require(im.mode == "RGB" and im.size == meta["size"], "wrong image")
            fingerprint = sha256(im.tobytes()).digest()
        require(fingerprint not in pixels, "duplicate pixels")
        pixels.add(fingerprint)
        frames.append(
            dict(
                group=group,
                image=str(path.relative_to(data)),
                sha256=digest(path),
                labels=labels,
                **meta,
            )
        )

    with ZipFile(data / "VIS1/ground_truth.zip") as archive:
        for v, folder, size in ((1, "VIS1", (1920, 1216)), (2, "VIS12", (1521, 691))):
            member = f"ground_truth/view{v}/0001.txt"
            rows = archive.read(member).decode().splitlines()
            last = max(int(line.split()[0]) for line in rows)
            for n in FRAMES:
                labels = muvi(rows, n)
                require(bool(labels) == (n <= last), "unexpected coverage gap")
                add(
                    f"view{v}",
                    data / folder / f"{n:06d}.png",
                    labels,
                    size=size,
                    source=member,
                    last_label_frame=last,
                )
    table = json.loads((data / "VIS3/train.json").read_text())
    require(
        {c["id"]: c["name"] for c in table["categories"]}
        == dict(enumerate(CATEGORIES)),
        "class map",
    )
    counts = Counter(r["id"] for r in table["images"])
    ids = set()
    for tag, numbers in FISH.items():
        for n in numbers:
            name = f"camera3_{tag}_{n}.png"
            (row,) = (r for r in table["images"] if r["file_name"] == name)
            require(counts[row["id"]] == 1, "ambiguous image ID")
            labels = []
            for a in table["annotations"]:
                if a["image_id"] != row["id"]:
                    continue
                require(
                    a["id"] not in ids and not a["iscrowd"] and not a.get("ignore"),
                    "duplicate or unsupported label",
                )
                ids.add(a["id"])
                r = label(a["id"], CATEGORIES[a["category_id"]], a["bbox"])
                require(
                    r["box"][2] <= row["width"] and r["box"][3] <= row["height"],
                    "COCO overrun",
                )
                labels.append(r)
            require(labels, "missing FishEye annotations")
            add(
                tag,
                data / "VIS3" / name,
                labels,
                size=(row["width"], row["height"]),
                image_id=row["id"],
            )
    annotations = {
        p: digest(data / p) for p in ("VIS1/ground_truth.zip", "VIS3/train.json")
    }
    manifest = annotations | {f["image"]: f["sha256"] for f in frames}
    require(
        sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == SAMPLE,
        "changed sample",
    )
    return frames, annotations


def model_for(folder, name):
    import torch

    filename, expected = WEIGHTS[name]
    data = (folder / "TV1" / filename).read_bytes()
    require(sha256(data).hexdigest() == expected, "checkpoint digest mismatch")
    from torchvision.models import detection
    from torchvision.ops import FrozenBatchNorm2d

    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    make = getattr(detection, "fasterrcnn_" + name)
    model = make(weights=None, weights_backbone=None)
    if name.startswith("mobile"):
        # Match the official trained backbone branch while disabling both fetches.
        for path, layer in list(model.backbone.body.named_modules()):
            if isinstance(layer, torch.nn.BatchNorm2d):
                model.backbone.body.set_submodule(
                    path, FrozenBatchNorm2d(layer.num_features)
                )
    model.load_state_dict(state, strict=True)
    return model.eval()


def infer(data, frames, device):
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    records = {}
    with torch.inference_mode():
        for name in WEIGHTS:
            model = model_for(data, name).to(device)
            start = time.monotonic()
            results = []
            for f in frames:
                with Image.open(data / f["image"]) as im:
                    prediction = model([to_tensor(im).to(device)])[0]
                b, c, s = (
                    prediction[k].cpu().tolist() for k in ("boxes", "labels", "scores")
                )
                require(all(0 <= p <= 1 for p in s), "invalid confidence")
                # Save every qualifying output including incompatible classes.
                results.append(
                    [
                        dict(box=box(x), coco=i, score=p)
                        for x, i, p in zip(b, c, s, strict=True)
                        if p >= 0.5
                    ]
                )
            records[name] = dict(seconds=time.monotonic() - start, predictions=results)
            print(name, device, len(results), records[name]["seconds"], flush=True)
            del model
    return records


def iou(a, b):
    def area(x):
        return (x[2] - x[0]) * (x[3] - x[1])

    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / (area(a) + area(b) - inter)


def match(labels, predictions):
    """Descending score, then native output order. Highest available IoU, then label order."""
    hits = {}
    for k, p in sorted(enumerate(predictions), key=lambda item: -item[1]["score"]):
        require(0 <= p["score"] <= 1, "invalid confidence")
        if p["score"] < 0.5:
            continue
        candidates = (
            (i, iou(r["box"], p["box"]))
            for i, r in enumerate(labels)
            if i not in hits and r["category"] == COCO.get(p["coco"])
        )
        i, overlap = max(candidates, key=lambda pair: pair[1], default=(None, 0))
        if overlap >= 0.5:
            hits[i] = dict(prediction=k, iou=overlap)
    return hits


def summarize(frames, records):
    totals = {}
    for name, run in records.items():
        for f, preds in zip(frames, run["predictions"], strict=True):
            labels = f["labels"]
            hits = match(labels, preds)
            f.setdefault("matches", {})[name] = hits
    for f in frames:
        group = totals.setdefault(
            f["group"], dict(images=0, scored=0, excluded_bike=0, counts={})
        )
        group["images"] += 1
        group["scored"] += bool(f["labels"])
        for i, r in enumerate(f["labels"]):
            if r["category"] == "Bike":
                group["excluded_bike"] += 1
                continue
            x, y, u, v = r["box"]
            for field in (
                "all",
                r["category"],
                "area<=4096" if (u - x) * (v - y) <= 4096 else "area>4096",
            ):
                counts = group["counts"].setdefault(field, Counter())
                counts["labels"] += 1
                for name, matches in f["matches"].items():
                    counts[name] += int(i in matches)
    return totals


def sheets(data, output, frames, records):
    """Illustrative post-run selections. The scored set always includes all eligible labels."""
    from PIL import Image, ImageDraw, ImageFont

    require(EXAMPLES, "unconfigured inspection cases")
    pages = {
        "muvi": ("MuVi   /   U. Nguyen, LUH   /   CC BY-NC 3.0", EXAMPLES["muvi"]),
        "fish": (
            "FishEye8K   /   Gochoo et al., NCHC   /   private noncommercial study",
            EXAMPLES["fish"],
        ),
        "missing": (
            "MuVi   /   U. Nguyen, LUH   /   CC BY-NC 3.0   /   unlabelled frames",
            EXAMPLES["missing"],
        ),
    }
    for page, (source, examples) in pages.items():
        sheet = Image.new("RGB", (1140, 114 + 270 * len(examples)), "#101e2b")
        d = ImageDraw.Draw(sheet)

        def text(x, y, value, size=17, color="#e6eef5"):
            d.text((x, y), value, fill=color, font=ImageFont.load_default(size=size))

        text(18, 10, source, 20)
        text(
            18,
            42,
            "Private   /   same class, score >= 0.50   /   green marks the target match, amber shows other predictions.",
        )
        for col, name in enumerate(("Reference", "MobileNet V3", "ResNet50 V2")):
            text(18 + 376 * col, 75, name, 20, "#9ab7cb")
        for row, (idx, ident) in enumerate(examples):
            f = frames[idx]
            with Image.open(data / f["image"]) as im:
                if ident is None:
                    label_idx = None
                    category = "Pedestrian"
                    region = (0, 0, *im.size)
                    title = "No labels   /   excluded"
                else:
                    label_idx = next(
                        i for i, r in enumerate(f["labels"]) if r["id"] == ident
                    )
                    r = f["labels"][label_idx]
                    category = r["category"]
                    a, b, c, e = r["box"]
                    w = max(92, (c - a) * 1.8, (e - b) * 2.4)
                    region = tuple(
                        round(t)
                        for t in (
                            (a + c - w) / 2,
                            (b + e - w * 0.6) / 2,
                            (a + c + w) / 2,
                            (b + e + w * 0.6) / 2,
                        )
                    )
                    title = f"{category}  #{ident}"
                y = 109 + row * 270
                for col, model in enumerate([None, *records]):
                    tile = im.crop(region)
                    x = 18 + 376 * col
                    if ident is None:
                        tile.thumbnail((360, 216))
                    else:
                        tile = tile.resize((360, 216))
                    color = "#58e6fa"
                    target = None
                    if model is None:
                        boxes = [] if ident is None else [r["box"]]
                        caption = f"{Path(f['image']).stem}  /  {title}"
                        if page == "muvi":
                            caption = f"{f['group']}  /  " + caption
                    else:
                        preds = records[model]["predictions"][idx]
                        boxes = [
                            p["box"] for p in preds if COCO.get(p["coco"]) == category
                        ]
                        match_info = f["matches"][model].get(label_idx)
                        caption = "Unscored" if ident is None else "Miss"
                        color = "#ffbc78"
                        if match_info:
                            caption = f"Hit    /    IoU {match_info['iou']:.3f}"
                            color = "#71ecb0"
                            target = preds[match_info["prediction"]]["box"]
                            boxes.remove(target)
                            boxes.append(target)
                    for rect in boxes:
                        u, v, h, k = rect
                        primary = model is None or rect == target
                        sx = tile.width / (region[2] - region[0])
                        sy = tile.height / (region[3] - region[1])
                        ImageDraw.Draw(tile).rectangle(
                            (
                                (u - region[0]) * sx,
                                (v - region[1]) * sy,
                                (h - region[0]) * sx,
                                (k - region[1]) * sy,
                            ),
                            outline=color if primary else "#ffbc78",
                            width=3 if primary else 2,
                        )
                    text(x, y, caption, 16, color)
                    sheet.paste(tile, (x, y + 26))
        sheet.save(output / f"vision-{page}.jpg", quality=94)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="private report directory"
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    require(SAMPLE and EXAMPLES, "unconfigured vision study")
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)

    import torch
    import torchvision

    frames, annotations = inputs(args.data)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fallback = "MPS unavailable" if device == "cpu" else None
    try:
        records = infer(args.data, frames, device)
    except (RuntimeError, NotImplementedError) as exc:
        if device != "mps" or "mps" not in str(exc).lower():
            raise
        fallback = str(exc)[:500]
        print("Retrying entire comparison on CPU", fallback, flush=True)
        device = "cpu"
        records = infer(args.data, frames, device)
    summary = summarize(frames, records)
    report = dict(
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        device=device,
        fallback=fallback,
        weights=WEIGHTS,
        annotations=annotations,
        sample=SAMPLE,
        score_min=0.5,
        iou_min=0.5,
        class_map=COCO,
        script_sha256=digest(Path(__file__)),
        summary=summary,
        frames=frames,
        models=records,
    )
    sheets(args.data, args.output, frames, records)
    staged = args.output / "vision.json.tmp"
    staged.write_text(json.dumps(report, allow_nan=False) + "\n")
    staged.replace(args.output / "vision.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
