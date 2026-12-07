"""Iteration-based NRSANet training, original-size evaluation and tiled inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from gpu_runtime import Precision, floats, require_device

from nrsanet import ModelConfig, NRSANet
from nrsanet.checkpoint import atomic_save, capture_rng, load_model, restore_rng, seed_everything
from nrsanet.data import InputSpec, SegmentationDataset, collate, read_image, read_json, validate_disjoint
from nrsanet.inference import colors_for, export_prediction, predict
from nrsanet.losses import HybridLoss
from nrsanet.metrics import Confusion
from nrsanet.scattering import ScatteringConfig


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def learning_rate(step, options, maximum):
    base = options.get("lr", 6e-5)
    warmup = options.get("warmup_iters", 1500)
    if warmup > 0 and step < warmup:
        return base*(.001+.999*step/warmup)
    elapsed, remaining = step-warmup, max(maximum-warmup, 1)
    if options.get("schedule", "poly") == "poly":
        return max(options.get("min_lr", 1e-6), base*max(0., 1-elapsed/remaining)**options.get("power", .9))
    if options["schedule"] == "cyclic":
        phase = (elapsed % options.get("cycle_iters", 4000))/options.get("cycle_iters", 4000)
        triangle = 1-abs(2*phase-1)
        low, high = options.get("min_lr", 1e-6), options.get("max_lr", 1e-4)
        return low+(high-low)*triangle
    raise ValueError("schedule must be poly or cyclic")


class BatchStream:
    def __init__(self, dataset, batch_size, generator, state=None):
        self.dataset, self.batch_size, self.generator = dataset, batch_size, generator
        self.order = state["order"] if state else []
        self.position = state["position"] if state else 0

    def next(self):
        indices = []
        while len(indices) < self.batch_size:
            if self.position == len(self.order):
                self.order = torch.randperm(len(self.dataset), generator=self.generator).tolist()
                self.position = 0
            take = min(self.batch_size-len(indices), len(self.order)-self.position)
            indices.extend(self.order[self.position:self.position+take]); self.position += take
        return collate([self.dataset[i] for i in indices])

    def state(self):
        return {"order": self.order, "position": self.position}


def train(args):
    config = read_json(args.config)
    cfg, options = ModelConfig(**config["model"]), config["training"]
    if getattr(args, "batch_size", None) is not None:options["batch_size"] = args.batch_size
    if getattr(args, "no_amp", False):options["amp"] = False
    maximum = options.get("max_iters", 160000) if args.iters is None else args.iters
    if maximum < 1 or options.get("batch_size", 4) < 1 or args.val_interval < 1:
        raise ValueError("Iteration counts and batch size must be positive")
    if not 0 <= options.get("warmup_iters", 1500) < maximum:
        raise ValueError("warmup_iters must be smaller than max_iters")
    device = require_device(args.device)
    seed_everything(options.get("seed", 42))
    stats = read_json(args.statistics)
    spec = InputSpec(**config.get("input", {})); scatter = ScatteringConfig(**config.get("scattering", {}))
    if hashlib.sha256(Path(args.train).read_bytes()).hexdigest() != stats["manifest_sha256"]:
        raise ValueError("Calibration statistics were not built from this training manifest")
    if spec.to_dict() != stats["input_spec"] or cfg.num_classes != stats["num_classes"]:
        raise ValueError("Input calibration/class count differs from the training statistics")
    training = SegmentationDataset(args.train, cfg.num_classes, stats["templates"], options.get("size", 256), True, spec, stats.get("palette"), scatter)
    validation = SegmentationDataset(args.val, cfg.num_classes, stats["templates"], options.get("size", 256), False, spec, stats.get("palette"), scatter)
    validate_disjoint(training, validation)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    if (output/"last.pt").exists() and not args.resume:
        raise FileExistsError("Run folder exists; resume last.pt or choose another output folder")
    signature = {"config": config, "maximum": maximum, "train": str(Path(args.train).resolve()), "val": str(Path(args.val).resolve()),
                 "statistics_sha256": hashlib.sha256(Path(args.statistics).read_bytes()).hexdigest(),
                 "validation_sha256": hashlib.sha256(Path(args.val).read_bytes()).hexdigest(), "val_interval": args.val_interval}
    model = NRSANet(cfg).to(device)
    if args.encoder_weights and not args.resume:
        model.backbone.load_pretrained(args.encoder_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.get("lr", 6e-5), betas=(.9, .999), weight_decay=options.get("weight_decay", .01))
    use_amp = bool(options.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = HybridLoss(stats["class_weights"], options.get("loss_alpha", .5)).to(device)
    generator = torch.Generator().manual_seed(options.get("seed", 42))
    start, best, stream_state = 0, float("inf"), None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if signature != state["training_signature"]:
            raise ValueError("Resume requires the same configuration, data and calibration files")
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], generator)
        start, best, stream_state = state["iteration"]+1, state["best_validation_loss"], state["stream"]
    stream = BatchStream(training, options.get("batch_size", 4), generator, stream_state)
    write_json(output/"config.json", signature)
    for iteration in range(start, maximum):
        model.train()
        images, masks, priors, _ = stream.next()
        images, masks, priors = images.to(device), masks.to(device), priors.to(device)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(iteration, options, maximum)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = criterion(model(images, priors), masks)
        if not torch.isfinite(loss["total"]):
            raise FloatingPointError("Nonfinite training loss")
        scaler.scale(loss["total"]).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), options.get("grad_clip", 1.), error_if_nonfinite=True)
        scaler.step(optimizer); scaler.update()
        if (iteration+1) % args.val_interval != 0 and iteration+1 != maximum:
            continue
        model.eval(); total = 0.
        with torch.no_grad():
            for j in range(len(validation)):
                x, y, p, _ = collate([validation[j]])
                total += criterion(model(x.to(device), p.to(device)), y.to(device))["total"].item()
        val_loss = total/len(validation); improved = val_loss < best; best = min(best, val_loss)
        state = {"model": model.state_dict(), "model_config": cfg.to_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "iteration": iteration, "best_validation_loss": best, "training_signature": signature, "rng": capture_rng(generator),
                 "stream": stream.state(), "statistics": stats, "scattering_config": scatter.to_dict(), "classes": config["classes"],
                 "colors": config.get("colors", colors_for(cfg.num_classes))}
        atomic_save(state, output/"last.pt")
        if improved:
            atomic_save(state, output/"best.pt")
        record = {"iteration": iteration+1, "train_loss": float(loss["total"].detach()), "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]}
        with (output/"history.jsonl").open("a", encoding="utf-8") as handle: handle.write(json.dumps(record)+"\n")
        print(json.dumps(record), flush=True)


def run_prediction(args):
    model, state = load_model(args.checkpoint, args.device)
    stats = state["statistics"]
    image = read_image(args.image, InputSpec(**stats["input_spec"]))
    probability = predict(model, image, stats["templates"], ScatteringConfig(**state["scattering_config"]), args.size, args.device, args.tile, args.overlap)
    export_prediction(image, probability, state["colors"], args.output)
    write_json(Path(args.output)/"labels.json", {"classes": state["classes"], "colors": state["colors"]})
    print(f"Saved original-size prediction to {Path(args.output).resolve()}")


def evaluate(args):
    model, state = load_model(args.checkpoint, args.device)
    stats = state["statistics"]; classes = model.config.num_classes
    dataset = SegmentationDataset(args.manifest, classes, stats["templates"], args.size, False, InputSpec(**stats["input_spec"]), stats.get("palette"))
    metric = Confusion(classes)
    for i in range(len(dataset)):
        image, target = dataset.raw(i)
        probabilities = predict(model, image, stats["templates"], ScatteringConfig(**state["scattering_config"]), args.size, args.device, args.tile, args.overlap)
        metric.update(probabilities.argmax(0), target)
    result = {"metrics": metric.results(), "classes": state["classes"], "images": len(dataset), "size": args.size, "tile": args.tile}
    write_json(Path(args.output)/"metrics.json", result); print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train"); p.add_argument("--config", default=str(Path(__file__).parent/"configs/paper.json"))
    for name in ("train", "val", "statistics"): p.add_argument("--"+name, required=True)
    p.add_argument("--output", default="runs/nrsanet"); p.add_argument("--resume"); p.add_argument("--encoder-weights")
    p.add_argument("--batch-size", type=int); p.add_argument("--no-amp", action="store_true")
    p.add_argument("--iters", type=int); p.add_argument("--val-interval", type=int, default=1000)
    for name in ("predict", "evaluate"):
        q = sub.add_parser(name); q.add_argument("--checkpoint", required=True)
        q.add_argument("--image" if name == "predict" else "--manifest", required=True)
        q.add_argument("--output", default="outputs/"+name); q.add_argument("--size", type=int, default=256)
        q.add_argument("--tile", type=int); q.add_argument("--overlap", type=int, default=32)
    for q in sub.choices.values():
        q.add_argument("--device", default="cpu"); q.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or getattr(args, "size", 32) < 32: parser.error("threads >= 1 and size >= 32 are required")
    torch.set_num_threads(args.threads)
    {"train": train, "predict": run_prediction, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
