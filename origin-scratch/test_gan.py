import unittest,torch
import gan_core as a
class TestGAN(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);self.g,self.d=a.models();self.x=torch.rand(2,3,64,64);self.z=torch.randn(2,64)
 def test_shape_params(self):
  y=self.g(self.z);self.assertEqual(tuple(y.shape),(2,3,64,64));self.assertTrue(((y>=0)&(y<=1)).all())
  self.assertEqual(tuple(self.d(y).shape),(2,));n=sum(p.numel() for p in self.g.parameters());self.assertTrue(300000<=n<=800000)
 def test_global_receptive(self):
  # Deterministic positive weights excite every receptive path including opposite corners.
  with torch.no_grad():
   for p in self.d.parameters():p.fill_(.005)
  x=torch.ones(1,3,64,64,requires_grad=True);self.d(x).sum().backward()
  self.assertTrue((x.grad.abs().sum(1)>0).all())
 def test_augment_parity_and_gradient(self):
  x=self.x.clone().requires_grad_();p=a.augmentation_params(len(x),torch.Generator().manual_seed(1));y=a.augment(x,p)
  self.assertTrue(torch.equal(y,a.augment(x,p)));y.sum().backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(x.grad.abs().sum().item(),0)
  self.assertTrue((p[0].abs()<=2).all() and (p[1].abs()<=2).all() and (p[2].abs()<=.05).all())
 def test_seed_batch(self):
  self.g.eval();a0=a.sample(self.g,[1,2]);a1=a.sample(self.g,[2,1])
  self.assertTrue(torch.equal(a0[0],a1[1]));self.assertTrue(torch.equal(a0[0],a.sample(self.g,[1])[0]))
  self.assertFalse(set(a.PILOT)&set(a.HELD));self.assertEqual(a.PILOT,tuple(range(31801,31809)))
 def test_grad_isolation(self):
  # Unit isolation using minimal optimizer test double; no actual benchmark or model training.
  class Dummy:
   def __init__(self,m):self.m=m
   def zero_grad(self,set_to_none=True):self.m.zero_grad(set_to_none=set_to_none)
   def step(self):pass
  p=a.augmentation_params(2,torch.Generator().manual_seed(1))
  before=[x.clone() for x in self.g.parameters()]
  a.d_step(self.g,self.d,Dummy(self.d),self.x,self.z,p)
  self.assertTrue(all(x.grad is None for x in self.g.parameters()));self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in self.d.parameters()))
  self.assertTrue(all(torch.equal(x,y) for x,y in zip(before,self.g.parameters())))
  before=[x.clone() for x in self.d.parameters()]
  a.g_step(self.g,self.d,Dummy(self.g),self.z,p)
  self.assertTrue(all(x.grad is None for x in self.d.parameters()));self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in self.g.parameters()))
  self.assertTrue(all(torch.equal(x,y) for x,y in zip(before,self.d.parameters())))
 def test_hinge(self):
  self.assertEqual(float(a.d_loss(torch.tensor([2.]),torch.tensor([-2.]))),0.)
  self.assertEqual(float(a.g_loss(torch.tensor([2.]))),-2.)
if __name__=='__main__':unittest.main()
