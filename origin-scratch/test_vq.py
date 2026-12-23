import unittest,torch
import vq_core as v
class VQTests(unittest.TestCase):
 def test_distance_and_tie(self):
  z=torch.tensor([[[[0.,2.]],[[0.,0.]]]])
  e=torch.tensor([[0.,0.],[2.,0.],[1.,0.]])
  ids=v.nearest(z,e);self.assertEqual(ids.tolist(),[[[0,1]]])
  self.assertEqual(v.nearest(torch.ones(1,2,1,1)*0.5,e).item(),0)
 def test_shape_grad_and_checkpoint(self):
  torch.set_num_threads(1);m=v.model(42);x=torch.rand(2,3,64,64);o=m(x)
  self.assertEqual(tuple(o['pred'].shape),(2,3,64,64));self.assertEqual(tuple(o['ids'].shape),(2,16,16));self.assertTrue(o['ids'].max()<64)
  loss=v.objective(o,x);loss.backward()
  self.assertGreater(float(m.encoder[0].weight.grad.abs().sum()),0);self.assertGreater(float(m.codebook.weight.grad.abs().sum()),0)
  self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
  self.assertTrue(torch.equal(m.decode_indices(o['ids']),o['pred']))
 def test_equal_rate_baseline(self):
  torch.set_num_threads(1);x=torch.rand(4,3,64,64,generator=torch.Generator().manual_seed(7));pal=v.palette(x)
  self.assertEqual(tuple(pal.shape),(64,3));ids,out=v.palette_reconstruct(x,pal);self.assertEqual(tuple(ids.shape),(4,16,16));self.assertEqual(tuple(out.shape),tuple(x.shape));self.assertEqual(v.BITS,1536)
  self.assertTrue(torch.equal(pal,v.palette(x)))
 def test_occupancy(self):
  c=v.occupancy(torch.zeros(2,16,16,dtype=torch.long));self.assertEqual(c['active'],1);self.assertEqual(c['largest_fraction'],1);self.assertEqual(c['perplexity'],1);self.assertFalse(v.occupancy_pass(c))
  c=v.occupancy(torch.arange(64).repeat(8).reshape(2,16,16));self.assertEqual(c['active'],64);self.assertAlmostEqual(c['perplexity'],64);self.assertTrue(v.occupancy_pass(c))
 def test_class_grid_diagnostic(self):
  ids=torch.arange(64).repeat(4).reshape(1,16,16).repeat(3,1,1);ids[2,0,0]=1
  d=v.grid_diagnostic(ids)
  self.assertEqual(d['unique_grids'],2);self.assertEqual(d['grids'],3)
  self.assertEqual(d['active'],64);self.assertGreater(d['perplexity'],63)
 def test_train_schedule(self):
  a=v.batch(0,24,24);b=v.batch(0,24,24);self.assertEqual(a,b);self.assertNotEqual(a,v.batch(1,24,24))
if __name__=='__main__':unittest.main()
