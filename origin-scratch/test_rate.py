import unittest,torch,tempfile,pathlib
import rate_core as r
class RateTests(unittest.TestCase):
 def test_expand_exact_and_deterministic(self):
  torch.set_num_threads(2);torch.manual_seed(8);base=r.v.model(421).eval().requires_grad_(False)
  pts=torch.randn(1024,16)
  extra1,s1=r.new_vectors(pts,base.codebook.weight.detach(),max_candidates=512,iterations=3)
  extra2,s2=r.new_vectors(pts,base.codebook.weight.detach(),max_candidates=512,iterations=3)
  self.assertTrue(torch.equal(extra1,extra2));self.assertEqual(tuple(extra1.shape),(192,16));self.assertEqual(s1,s2)
  a,b=r.clones(base,extra1)
  self.assertTrue(torch.equal(a.codebook.weight,b.codebook.weight[:64]))
  self.assertEqual(r.c.tensor_hash(base),r.c.tensor_hash(a))
  self.assertEqual(r.c.tensor_hash(a.encoder),r.c.tensor_hash(b.encoder));self.assertEqual(r.c.tensor_hash(a.decoder),r.c.tensor_hash(b.decoder))
  self.assertEqual(sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters()),3072)
 def test_occupancy(self):
  x=torch.arange(256).reshape(1,16,16);q=r.occupancy_rate(x,256)
  self.assertEqual(q['active'],256);self.assertEqual(q['new_active'],192);self.assertEqual(q['new_mass'],.75);self.assertTrue(r.occupancy_pass(q))
  self.assertFalse(r.occupancy_pass(r.occupancy_rate(torch.zeros_like(x),256)))
 def test_schedule_determinism(self):
  x=r.plan(10);self.assertEqual(x,r.plan(10));self.assertNotEqual(x,r.plan(11));self.assertEqual(len(x[0]),4);self.assertTrue(all(0<=i<128 for i in x[0]))
 def test_synthetic_checkpoint_roundtrip(self):
  torch.manual_seed(9);base=r.v.model(421).eval().requires_grad_(False);a,b=r.clones(base,torch.randn(192,16))
  with tempfile.TemporaryDirectory() as td:
   for m,k in ((a,64),(b,256)):
    p=pathlib.Path(td)/f'{k}.pt';torch.save({'weights':m.state_dict(),'K':k},p);q=torch.load(p,map_location='cpu',weights_only=True);z=r.v.model(421)
    if k==256:z.codebook=torch.nn.Embedding(256,16)
    z.load_state_dict(q['weights'],strict=True);self.assertEqual(r.c.tensor_hash(z),r.c.tensor_hash(m))
 def test_small_input_rejected(self):
  with self.assertRaises(ValueError):r.new_vectors(torch.zeros(100,16),torch.zeros(64,16))
 def test_actual_synthetic_backward(self):
  torch.set_num_threads(2);torch.manual_seed(11);base=r.v.model(421).eval().requires_grad_(False);a,b=r.clones(base,torch.randn(192,16));x=torch.rand(4,3,64,64)
  for m in (a,b):
   opt=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False);h=r.c.tensor_hash(m);z=r.update(m,opt,x);self.assertGreater(z['grad_norm'],0);self.assertNotEqual(h,r.c.tensor_hash(m))
if __name__=='__main__':unittest.main()
