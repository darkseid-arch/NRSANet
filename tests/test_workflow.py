import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

import prepare_data
import run
from nrsanet.checkpoint import load_model
from nrsanet.synthetic import write_demo_data

ROOT = Path(__file__).resolve().parents[1]


def test_calibration_training_exact_resume_and_original_size_inference(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    data = write_demo_data(tmp_path/"data", size=32)
    config = json.loads((ROOT/"configs/cpu.json").read_text())
    config["training"].update(max_iters=4, warmup_iters=1, size=32)
    cfg = tmp_path/"config.json"; cfg.write_text(json.dumps(config))
    stats = tmp_path/"statistics.json"
    prepare_data.calibrate(argparse.Namespace(config=cfg, manifest=data/"train.json", palette=None, output=stats))
    args = argparse.Namespace(config=cfg,train=data/"train.json",val=data/"val.json",statistics=stats,
                              output=tmp_path/"continuous",iters=None,val_interval=2,device="cpu",resume=None,encoder_weights=None)
    run.train(args)
    complete = torch.load(args.output/"last.pt",weights_only=True)
    args.output = tmp_path/"resumed"
    save = run.atomic_save
    class Interrupted(Exception): pass
    def interrupt_after_checkpoint(value,path):
        save(value,path)
        if Path(path).name == "last.pt": raise Interrupted()
    with monkeypatch.context() as patch:
        patch.setattr(run,"atomic_save",interrupt_after_checkpoint)
        with pytest.raises(Interrupted): run.train(args)
    args.resume = args.output/"last.pt"
    run.train(args)
    resumed = torch.load(args.output/"last.pt",weights_only=True)
    assert complete["iteration"] == resumed["iteration"] == 3
    for name,value in complete["model"].items():
        torch.testing.assert_close(value,resumed["model"][name],rtol=0,atol=0,msg=name)
    image = tmp_path/"rectangular.png"
    Image.fromarray(np.full((37,51),90,np.uint8)).save(image)
    output = tmp_path/"prediction"
    run.run_prediction(argparse.Namespace(checkpoint=args.resume,device="cpu",image=image,size=32,tile=32,overlap=8,output=output))
    probabilities = np.load(output/"probabilities.npy")
    assert probabilities.shape == (3,37,51)
    np.testing.assert_allclose(probabilities.sum(0),1,atol=1e-6)
    run.evaluate(argparse.Namespace(checkpoint=args.resume,device="cpu",manifest=data/"test.json",size=32,tile=None,overlap=8,output=tmp_path/"evaluation"))
    metrics = json.loads((tmp_path/"evaluation/metrics.json").read_text())["metrics"]
    assert 0 <= metrics["mIoU"] <= 1
    changed = json.loads(stats.read_text()); changed["manifest_sha256"] = "invalid"; stats.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="Calibration"): run.train(args)


def test_demo_exports_self_contained_viewer_and_loadable_model(tmp_path):
    subprocess.run([sys.executable,str(ROOT/"demo.py"),"--output",str(tmp_path),"--steps","1","--size","32"],check=True,capture_output=True,text=True)
    document = (tmp_path/"NRSANet_Demo.html").read_text()
    assert document.count("data:image/png;base64,") == 12
    assert '<script src=' not in document and 'https://' not in document
    assert all(token in document for token in ('id="looks"','id="opacity"','id="toggle"'))
    model,state = load_model(tmp_path/"demo.pt")
    assert model.config.num_classes == 3 and len(state["statistics"]["templates"]["models"]) == 3


def test_learning_rate_modes_and_warmup():
    options = {"lr":1.,"min_lr":.01,"warmup_iters":2,"power":1.,"schedule":"poly"}
    assert run.learning_rate(0,options,10) == pytest.approx(.001)
    assert run.learning_rate(2,options,10) == 1.
    assert run.learning_rate(6,options,10) == .5
    options.update(schedule="cyclic",max_lr=2.,cycle_iters=4)
    assert run.learning_rate(2,options,10) == .01
    assert run.learning_rate(4,options,10) == 2.
