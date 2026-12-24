import unittest,torch,numpy as np
from PIL import Image
import spatial_prior_core as s
class TestPrior(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);self.m=s.models();self.x=torch.randint(0,64,(1,16,16));self.y=torch.randint(0,64,(1,32,32))
 def test_alignment(self):
  x=self.x;z,t=s.logits(self.m['A16'],'A16',x);self.assertEqual(tuple(z.shape),(1,256,64));self.assertTrue(torch.equal(t,x.flatten(1)))
  x=self.y;z,t=s.logits(self.m['B32'],'B32',x);self.assertEqual(tuple(z.shape),(1,256,4,64));self.assertTrue(torch.equal(s.native('B32',t),x))
 def test_leakage(self):
  for arm,x in [('A16',self.x),('B32',self.y)]:
   z,t=s.logits(self.m[arm],arm,x);q=t.clone()
   if arm=='A16':q[:,20:]=(q[:,20:]+1)%64
   else:q[:,20:]=(q[:,20:]+1)%64
   w,_=s.logits(self.m[arm],arm,s.native(arm,q));torch.testing.assert_close(z[:,:20],w[:,:20],rtol=0,atol=0)
   if arm=='B32':torch.testing.assert_close(z[:,20,0],w[:,20,0],rtol=0,atol=0)
   else:torch.testing.assert_close(z[:,20],w[:,20],rtol=0,atol=0)
 def test_seed_batch(self):
  for arm,m in self.m.items():
   a=s.sample(m,arm,[1,2],steps=5);b=s.sample(m,arm,[2,1],steps=5)
   self.assertTrue(torch.equal(a[0],b[1]));self.assertTrue(torch.equal(a[1],b[0]))
   self.assertTrue(torch.equal(a[0],s.sample(m,arm,[1],steps=5)[0]))
 def test_gradient(self):
  for arm,x in [('A16',self.x),('B32',self.y)]:
   m=self.m[arm];l=s.nll(m,arm,x);l.backward()
   self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
 def test_schedule(self):
  for n in (0,999):self.assertEqual(s.plan(n),s.plan(n));self.assertEqual(len(s.plan(n)[0]),4)
 def test_copy(self):
  x=self.x[0];im=Image.new('RGB',(128,128),'white');q=s.nearest(x,self.x,im,[np.array(im,dtype=np.int16)],[s.dhash(im)])
  self.assertTrue(q['near_copy_gate_fail']);self.assertEqual(q['nearest_grid_hamming_fraction'],0)
 def test_freeze_and_seed_scope(self):
  self.assertEqual(s.PILOT,tuple(range(31701,31709)));self.assertFalse(set(s.PILOT)&set(s.HELD))
  for arm,m in self.m.items():
   m.eval().requires_grad_(False);before={k:v.clone() for k,v in m.state_dict().items()}
   s.sample(m,arm,[31701],steps=3)
   self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.state_dict().items()))
 def test_report_distance_privacy(self):
  x=self.x[0];im=Image.new('RGB',(128,128),'white')
  d=s.nearest(x,self.x,im,[np.array(im,dtype=np.int16)],[s.dhash(im)])
  self.assertTrue(all(isinstance(v,(int,float,bool)) for v in d.values()))
if __name__=='__main__':unittest.main()
