"""Small inference and arithmetic checks. No optimizer, recordings or weights needed."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch
from autodl_fac import core
from autodl_fac.pipeline import decision
from speechpred.data import write_json


class BoundaryTests(unittest.TestCase):
    @torch.inference_mode()
    def test_parameter_counts_and_shapes(self):
        ids = torch.zeros((1, 80, 6), dtype=torch.long)
        feat = torch.zeros((1, 80, 256))
        for arm, n, shape in zip(core.ARMS, (5557888,4864000,4929792),
                                 [(1,1,6,1024),(1,1,256),(1,2,256)]):
            model = core.Predictor(arm).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), n)
            self.assertEqual(tuple(model(ids, feat).shape), shape)
        with self.assertRaises(ValueError):
            core.history(None, torch.zeros((1,16200)))

    def test_same_forecast_different_neighbor(self):
        ids = torch.arange(80).reshape(1,80,1).expand(1,80,6)
        codes = torch.tensor([81,82]).reshape(1,2,1).expand(1,2,6)
        with patch.object(core, "quant", return_value=(codes,None)):
            out = core.forecast(None, {"repair": lambda *args: None}, ids, None)
        a,b = out["repair"],out["aux_only"]
        self.assertEqual(tuple(a.shape), (1,17,6))
        self.assertTrue(torch.equal(a[:,:15],b[:,:15]))
        self.assertTrue(torch.equal(a[:,-1],b[:,-1]))
        self.assertTrue(torch.equal(b[:,:16],ids[:,-16:]))
        self.assertTrue((a[:,-2]==81).all())

    def test_dual_mae(self):
        # Mock Z_q(v) = 2v. Per-position errors are 1.4 and 4.2.
        class Fixed:
            arm="repair"
            def __call__(self, ids, feat):
                return torch.tensor([1.,3.]).view(1,2,1).expand(2,2,256)
        def projected(codec, y):
            return None, (2*y.transpose(1,2)).unsqueeze(0).expand(6,-1,-1,-1)
        with patch.object(core,"quant",projected):
            batch=(torch.zeros(2,80,6),None,torch.zeros(2,2,256),None)
            self.assertAlmostEqual(core.objective(Fixed(),None,batch).item(),4.9,places=5)

    def test_selection_uses_validation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ["identity.json","index.json"]+[k+".pt" for k in core.ARMS]:
                (root/name).touch()
            scores=dict(stoi=.75,pesq=1.4,dnsmos=2.4)
            for quality, passed in [(1.399,False),(1.4,True)]:
                new=dict(scores,stoi=.76,pesq=quality)
                write_json(root/"validation.json",dict(utterances=200,speakers=10,frames=94295,
                           means=dict(emb=scores,repair=new)))
                self.assertEqual("repair" in decision(root)["models"],passed)
