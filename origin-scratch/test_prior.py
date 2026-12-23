import unittest,torch
import prior_core as p
class PriorTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_prefix_alignment(self):
  codes=torch.arange(256).reshape(1,-1)%64;seq,targets=p.teacher(codes,torch.tensor([1]));self.assertEqual(tuple(seq.shape),(1,257));self.assertEqual(seq[0,:2].tolist(),[65,66]);self.assertTrue(torch.equal(seq[:,2:],codes[:,:-1]));self.assertTrue(torch.equal(targets,codes))
  with self.assertRaises(ValueError):p.teacher(codes+64,torch.tensor([1]))
 def test_causal_future(self):
  m=p.model(421).eval();x=torch.randint(64,(2,256));seq,_=p.teacher(x,torch.tensor([0,1]));alt=seq.clone();alt[:,20:]=torch.randint(64,alt[:,20:].shape)
  with torch.no_grad():a=m(seq);b=m(alt)
  self.assertTrue(torch.allclose(a[:,:20],b[:,:20],atol=1e-6,rtol=0))
 def test_grad_and_class(self):
  m=p.model(421);x=torch.randint(64,(2,256));seq,t=p.teacher(x,torch.tensor([0,1]));out=m(seq)[:,1:];self.assertEqual(tuple(out.shape),(2,256,64))
  loss=torch.nn.functional.cross_entropy(out.reshape(-1,64),t.reshape(-1));loss.backward();self.assertTrue(all(z.grad is None or torch.isfinite(z.grad).all() for z in m.parameters()));self.assertGreater(float(m.embed.weight.grad[64:66].abs().sum()),0)
 def test_sampling_no_source_and_reproducibility(self):
  m=p.model(421);a=p.sample(m,[0,1],[9,9],steps=8);b=p.sample(m,[0,1],[9,9],steps=8)
  self.assertTrue(torch.equal(a,b));self.assertEqual(tuple(a.shape),(2,8));self.assertTrue((a>=0).all() and (a<64).all())
  c=p.sample(m,[0,1],[12,12],steps=8);self.assertFalse(torch.equal(a,c))
 def test_schedule_baselines(self):
  self.assertEqual(p.batch(4,24,24),p.batch(4,24,24));self.assertNotEqual(p.batch(4,24,24),p.batch(5,24,24))
  train=torch.arange(256).repeat(2,24,1)%64;pos,uni=p.baselines(train)
  self.assertTrue(torch.allclose(pos.sum(-1),torch.ones_like(pos.sum(-1))));self.assertTrue(torch.allclose(uni.sum(-1),torch.ones_like(uni.sum(-1))))
  self.assertTrue(torch.isfinite(p.baseline_nll(pos,train[0,:1],0)))
if __name__=='__main__':unittest.main()
