"""Create SAR segmentation manifests, training-only statistics and procedural examples."""
import argparse
import json
import os
from pathlib import Path
import random

from nrsanet.data import read_json


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def manifest(args):
    images, masks, output = Path(args.images).resolve(), Path(args.masks).resolve(), Path(args.output).resolve()
    groups = read_json(args.groups) if args.groups else {}
    rows = []
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"}:
            continue
        relative = image.relative_to(images)
        mask = masks/relative.with_suffix(args.mask_extension)
        if not mask.is_file():
            raise ValueError(f"No matching mask for {relative}")
        key = relative.as_posix()
        rows.append({"image": Path(os.path.relpath(image, output.parent)).as_posix(),
                     "mask": Path(os.path.relpath(mask, output.parent)).as_posix(), "group": groups.get(key, key)})
    if not rows:
        raise ValueError("No image/mask pairs found")
    write(output, rows)
    print(f"Saved {len(rows)} original image/mask pairs to {output}")


def split(args):
    source = Path(args.manifest).resolve()
    rows = read_json(source)
    if not isinstance(rows, list) or not rows or not 0 < args.val_fraction < 1:
        raise ValueError("Need nonempty input pairs and a validation fraction in (0,1)")
    buckets = {}
    for row in rows:
        group = str(row.get("group", row["image"]))
        buckets.setdefault(group, []).append(row)
    if len(buckets) < 2:
        raise ValueError("Need at least two source groups")
    keys = sorted(buckets)
    random.Random(args.seed).shuffle(keys)
    val_count = min(len(keys)-1, max(1, round(len(keys)*args.val_fraction)))
    selected = {"val": keys[:val_count], "train": keys[val_count:]}
    for name, group_keys in selected.items():
        output = Path(args.output).resolve()/f"{name}.json"
        result = []
        for key in group_keys:
            for row in buckets[key]:
                item = {**row, "group": key}
                for field in ("image", "mask"):
                    item[field] = Path(os.path.relpath((source.parent/row[field]).resolve(), output.parent)).as_posix()
                result.append(item)
        write(output, result)
        print(f"{name}: {len(result)} images, {len(group_keys)} disjoint groups")


def calibrate(args):
    import hashlib
    import numpy as np
    from nrsanet.data import SegmentationDataset, InputSpec, inverse_frequency
    from nrsanet.scattering import ScatteringConfig, fit_templates
    cfg = read_json(args.config)
    classes = cfg['model']['num_classes']
    if len(cfg['classes']) != classes:
        raise ValueError('Class-name count differs from model.num_classes')
    spec = InputSpec(**cfg.get('input', {})); scatter = ScatteringConfig(**cfg.get('scattering', {}))
    palette = read_json(args.palette) if args.palette else None
    dataset = SegmentationDataset(args.manifest, classes, None, input_spec=spec, palette=palette)
    counts = np.zeros(classes, np.int64)
    def samples():
        for i in range(len(dataset)):
            image, mask = dataset.raw(i)
            counts[:] += np.bincount(mask[mask != 255], minlength=classes)
            yield image, mask
    templates = fit_templates(samples(), classes, scatter)
    result = {'num_classes': classes, 'templates': templates, 'class_counts': counts.tolist(),
              'class_weights': inverse_frequency(counts).tolist(), 'input_spec': spec.to_dict(), 'palette': palette,
              'manifest_sha256': hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()}
    write(args.output, result)
    print('Saved training-only scattering templates and class statistics')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pairs = sub.add_parser('manifest')
    for name in ('images','masks','output'): pairs.add_argument('--'+name, required=True)
    pairs.add_argument('--mask-extension', default='.png'); pairs.add_argument('--groups')
    part = sub.add_parser('split'); part.add_argument('--manifest', required=True); part.add_argument('--output', required=True)
    part.add_argument('--val-fraction', type=float, default=.2); part.add_argument('--seed', type=int, default=42)
    calibration = sub.add_parser('calibrate')
    for name in ('manifest','config','output'): calibration.add_argument('--'+name, required=True)
    calibration.add_argument('--palette')
    demo = sub.add_parser('demo'); demo.add_argument('--output', default='data/demo'); demo.add_argument('--count', type=int, default=8); demo.add_argument('--size',type=int,default=64)
    args = parser.parse_args()
    if args.command == 'demo':
        from nrsanet.synthetic import write_demo_data
        print(write_demo_data(args.output,args.count,args.size))
    else:
        {'manifest':manifest,'split':split,'calibrate':calibrate}[args.command](args)


if __name__ == '__main__':
    main()
