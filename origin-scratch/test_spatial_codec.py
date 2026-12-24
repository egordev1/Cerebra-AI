import unittest,torch
import spatial_core as s
class TestSpatialCodec(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(2);self.base=s.v.model(421).eval().requires_grad_(False);self.x=torch.rand(2,3,64,64)
 def test_shape_weights(self):
  a,b=s.clones(self.base)
  self.assertEqual(list(a.state_dict()),list(b.state_dict()))
  self.assertTrue(all(torch.equal(t,b.state_dict()[k]) for k,t in a.state_dict().items()))
  self.assertEqual(s.c.tensor_hash(a),s.c.tensor_hash(b))
  for m,n in [(a,16),(b,32)]:
   y=m(self.x);self.assertEqual(tuple(y['ids'].shape),(2,n,n));self.assertEqual(tuple(y['pred'].shape),(2,3,64,64))
 def test_stride_pad(self):
  b=s.grid32(self.base);x=torch.rand(2,32,32,32)
  y=s.F.conv2d(s.F.pad(x,(1,2,1,2)),self.base.encoder[3].weight,self.base.encoder[3].bias)
  self.assertTrue(torch.equal(y,b.encoder[3](x)))
 def test_grad(self):
  a,b=s.clones(self.base);h=s.c.tensor_hash(self.base)
  for m in (a,b):
   l=s.v.objective(m(self.x),self.x);l.backward()
   self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
   self.assertGreater(sum(p.grad.abs().sum().item() for p in m.parameters()),0)
  self.assertEqual(h,s.c.tensor_hash(self.base))
 def test_palette32_shape(self):
  p=torch.rand(64,3);ids,out=s.palette32_reconstruct(self.x,p)
  self.assertEqual(tuple(ids.shape),(2,32,32));self.assertEqual(tuple(out.shape),(2,3,64,64))
 def test_plan(self):
  for i in (0,799):self.assertEqual(s.plan(i),s.plan(i));self.assertEqual(len(s.plan(i)[0]),4)
if __name__=='__main__':unittest.main()
