from pathlib import Path
import numpy as np
import pytest
from PIL import Image
import torch

from nrsanet.scattering import ScatteringConfig, ScatteringPrior, core_clusters, fit_templates, mixture_kl, fit_gmm
from nrsanet.synthetic import make_scene, write_demo_data
from nrsanet.data import InputSpec, read_image, SegmentationDataset, inverse_frequency, validate_disjoint
from nrsanet.metrics import Confusion
from nrsanet.backbone import PVT


def test_core_clustering_and_gmm_identity():
    points = np.array([[1,1],[1,2],[2,1],[20,20],[20,21],[21,20],[50,50]])
    labels = core_clusters(points,(64,64),epsilon=.06,min_points=3)
    assert labels[:3].tolist() == [0]*3 and labels[3:6].tolist() == [1]*3 and labels[-1] == -1
    model=fit_gmm(np.linspace(.1,.8,100)); assert mixture_kl(model,model) == pytest.approx(0)


def test_training_templates_and_prior_are_finite_deterministic():
    samples = [make_scene(7+i,32) for i in range(3)]
    cfg=ScatteringConfig(max_points=32,max_samples=128)
    templates=fit_templates(samples,3,cfg)
    prior=ScatteringPrior(3,templates,cfg)
    test,_=make_scene(100,32)
    left,right=prior(test),prior(test.copy())
    np.testing.assert_array_equal(left,right)
    assert left.shape==(4,32,32) and np.isfinite(left).all()
    np.testing.assert_allclose(left[1:].sum(0),1,atol=1e-6)
    flat=prior(np.zeros((32,32,3)))
    assert not flat[0].any() and np.isfinite(flat).all()


def test_calibration_and_polarimetric_band_validation(tmp_path):
    array=np.full((4,12,15),2048,np.uint16); np.save(tmp_path/'pol.npy',array)
    image=read_image(tmp_path/'pol.npy',InputSpec(scale=4096,bands=(0,1,3),layout='chw'))
    assert image.shape==(12,15,3) and np.all(image==.5)
    np.save(tmp_path/'complex.npy',np.ones((12,15),np.complex64))
    with pytest.raises(ValueError,match='Complex SAR'):read_image(tmp_path/'complex.npy')


def test_dataset_split_integrity_and_inverse_weights(tmp_path):
    root=write_demo_data(tmp_path,count=6,size=32)
    left=SegmentationDataset(root/'train.json',3,None,size=32,augment=True)
    right=SegmentationDataset(root/'val.json',3,None,size=32)
    validate_disjoint(left,right)
    with pytest.raises(ValueError,match='share'):validate_disjoint(left,left)
    x,y,p,_=left[0]; assert x.shape==(3,32,32) and p.shape==(4,32,32)
    assert set(y.unique().tolist()) <= {0,1,2,255}
    np.testing.assert_allclose(inverse_frequency([4,2,0]),[2/3,4/3,0],rtol=1e-6)


def test_confusion_metrics_ignore_and_absent_classes():
    metric=Confusion(3);metric.update(np.array([[0,1],[1,2]]),np.array([[0,1],[0,255]]))
    r=metric.results(); assert r['OA']==pytest.approx(2/3)
    assert r['IoU']==[.5,.5,None] and r['mIoU']==.5


def test_pretrained_pvt_import_strips_classification_fields(tmp_path):
    original=PVT('demo');state=original.state_dict()
    state['cls_token']=torch.zeros(1,1,96);state['head.weight']=torch.zeros(1000,96)
    state['pos_embed4']=torch.cat((torch.zeros(1,1,96),state['pos_embed4']),dim=1)
    torch.save({'model':state},tmp_path/'encoder.pt')
    loaded=PVT('demo');loaded.load_pretrained(tmp_path/'encoder.pt')
    for key, value in original.state_dict().items():torch.testing.assert_close(value,loaded.state_dict()[key])
