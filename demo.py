"""Train a compact model on synthetic SAR-like scenes and export an offline viewer."""
import argparse
import base64
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from nrsanet import ModelConfig, NRSANet
from nrsanet.checkpoint import atomic_save, seed_everything
from nrsanet.data import InputSpec, inverse_frequency
from nrsanet.inference import export_prediction
from nrsanet.losses import HybridLoss
from nrsanet.metrics import Confusion
from nrsanet.scattering import ScatteringConfig, ScatteringPrior, fit_templates
from nrsanet.synthetic import make_scene, NAMES, COLORS


def embedded(array):
    handle = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(handle, format="PNG")
    return "data:image/png;base64,"+base64.b64encode(handle.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/demo")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.size < 32 or args.threads < 1:
        parser.error("steps and threads must be positive; size must be >= 32")
    torch.set_num_threads(args.threads); seed_everything(19)
    started = time.perf_counter(); root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig(num_classes=3, backbone="demo", channels=16, heads=2, state_dim=8, checkpoint_attention=False)
    scatter = ScatteringConfig(max_points=64, max_samples=512)
    samples = [make_scene(seed, args.size, looks=looks) for seed, looks in [(11,1),(12,2),(13,4),(14,8),(15,2),(16,4)]]
    templates = fit_templates(samples, 3, scatter)
    prior = ScatteringPrior(3, templates, scatter)
    images = torch.stack([torch.from_numpy(x).permute(2,0,1) for x,y in samples])
    masks = torch.stack([torch.from_numpy(y) for x,y in samples])
    priors = torch.stack([torch.from_numpy(prior(x)) for x,y in samples])
    counts = np.bincount(masks.numpy().ravel(), minlength=3)
    weights = inverse_frequency(counts)
    model = NRSANet(cfg); optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    criterion = HybridLoss(weights); losses = []
    for step in range(args.steps):
        model.train(); indices = torch.tensor([step % 6, (step+3) % 6])
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images[indices], priors[indices]), masks[indices])["total"]
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite demo loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
        losses.append(float(loss.detach()))
        if (step+1) % 20 == 0: print(f"Demo iteration {step+1}/{args.steps}: loss={losses[-1]:.4f}", flush=True)
    cases = []; model.eval()
    for looks in (1,2,4,8):
        image, target = make_scene(901, args.size, looks)
        p = prior(image)
        with torch.no_grad():
            result = model(torch.from_numpy(image).permute(2,0,1)[None], torch.from_numpy(p)[None])
            probabilities = result["logits"][0].softmax(0).numpy()
        prediction = probabilities.argmax(0)
        export_prediction(image, probabilities, COLORS, root/f"looks_{looks}")
        metric = Confusion(3); metric.update(prediction,target)
        colored = np.asarray(COLORS, np.uint8)[prediction]
        truth = np.asarray(COLORS, np.uint8)[target]
        Image.fromarray(truth).save(root/f"looks_{looks}"/"ground_truth.png")
        Image.fromarray(np.rint(p[0]*255).astype(np.uint8)).save(root/f"looks_{looks}"/"scattering_strength.png")
        cases.append({"looks":looks,"input":embedded(np.rint(image*255)),"prediction":embedded(colored),
                      "truth":embedded(truth),"metrics":metric.results(),"predicted_classes":np.unique(prediction).tolist()})
    stats = {"num_classes":3,"templates":templates,"class_counts":counts.tolist(),"class_weights":weights.tolist(),
             "input_spec":InputSpec().to_dict(),"palette":None}
    atomic_save({"model":model.state_dict(),"model_config":cfg.to_dict(),"statistics":stats,
                 "scattering_config":scatter.to_dict(),"classes":NAMES,"colors":COLORS},root/"demo.pt")
    summary = {"scope":"Synthetic software demonstration; fixed scene geometry, held-out speckle seed. Not a real SAR benchmark.",
               "steps":args.steps,"size":args.size,"seed":19,"loss_first":losses[0],"loss_last":losses[-1],
               "seconds":time.perf_counter()-started,"parameters":sum(p.numel() for p in model.parameters()),
               "cases":[{k:v for k,v in c.items() if k not in ("input","prediction","truth")} for c in cases]}
    (root/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    legend = " ".join(f'<span><i style="background:rgb{tuple(color)}"></i>{name}</span>' for name,color in zip(NAMES,COLORS))
    document = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NRSANet | Interactive demo</title><style>
body{margin:0;background:#101a27;color:#e8eef7;font:16px/1.6 system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:38px 24px}
h1{font-size:36px;margin:5px 0}p{color:#afc0d3}label{display:inline-block;margin:8px 24px 8px 0}select,button{padding:8px;background:#23354b;color:white;border:1px solid #63758c;border-radius:6px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.panel{background:#1b2a3d;border-radius:12px;padding:16px}.stage{position:relative;aspect-ratio:1}
img{width:100%;image-rendering:pixelated;border-radius:6px}.stage img{position:absolute;inset:0}.legend span{display:inline-block;margin:12px 18px 0 0}.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:8px}
small{color:#afc0d3}@media(max-width:700px){.grid{grid-template-columns:1fr}h1{font-size:28px}}
</style><main><small>SAR SEMANTIC SEGMENTATION / OFFLINE VIEWER</small><h1>NRSANet</h1>
<p>Actual predictions from a compact model trained on synthetic reflectivity fields with multiplicative Gamma speckle.</p>
<label>Number of looks <select id="looks"><option>1</option><option>2</option><option selected>4</option><option>8</option></select></label>
<label>Prediction opacity <input id="opacity" type="range" min="0" max="100" value="55"></label><button id="toggle">Hide ground truth</button>
<div class="grid"><section class="panel"><h3>Speckled input</h3><img id="input" alt="Synthetic SAR-like input"></section>
<section class="panel"><h3>Model prediction</h3><div class="stage"><img id="base" alt="Input background"><img id="prediction" alt="Predicted classes"></div></section>
<section class="panel" id="truthPanel"><h3>Ground truth</h3><img id="truth" alt="Synthetic reference mask"></section></div>
<div class="legend">LEGEND</div><p id="status"></p><small>Fixed scene geometry with a held-out speckle seed. Changing looks selects precomputed inference results; training and inference run in Python. These examples do not establish real-data accuracy or noise robustness. No network connection required.</small>
<script>const cases=CASES;const get=id=>document.getElementById(id);
function update(){const c=cases.find(x=>String(x.looks)===get('looks').value);get('input').src=c.input;get('base').src=c.input;get('prediction').src=c.prediction;get('truth').src=c.truth;get('prediction').style.opacity=get('opacity').value/100;get('status').textContent='Synthetic mIoU: '+(100*c.metrics.mIoU).toFixed(1)+'% | '+c.looks+' looks';}
get('looks').addEventListener('change',update);get('opacity').addEventListener('input',update);get('toggle').addEventListener('click',()=>{const p=get('truthPanel');p.hidden=!p.hidden;get('toggle').textContent=p.hidden?'Show ground truth':'Hide ground truth';});update();</script></main></html>'''
    document = document.replace("LEGEND",legend).replace("CASES",json.dumps(cases,allow_nan=False))
    (root/"NRSANet_Demo.html").write_text(document,encoding="utf-8")
    image,target = make_scene(901,args.size,4)
    prediction = np.asarray(Image.open(root/"looks_4"/"prediction_color.png"))
    preview = Image.new("RGB",(960,420),"#101a27"); draw=ImageDraw.Draw(preview)
    draw.text((25,18),"NRSANet | synthetic inference demo",fill="white")
    for j,(title,array) in enumerate([("Speckled input",np.rint(image*255).astype(np.uint8)),("Model prediction",prediction),("Ground truth",np.asarray(COLORS,np.uint8)[target])]):
        x=25+j*310;draw.text((x,58),title,fill="white");preview.paste(Image.fromarray(array).resize((290,290),Image.Resampling.NEAREST),(x,90))
    draw.text((25,395),"Synthetic software check only. Fixed geometry; held-out speckle seed.",fill="#afc0d3")
    preview.save(root/"demo_preview.png")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__": main()
