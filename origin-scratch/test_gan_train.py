import unittest,time,torch,numpy as np
from PIL import Image
import gan_train as t
class TestGANTrain(unittest.TestCase):
 def test_source_guard(self):
  r=[{'id':i,'split':'train' if i<128 else 'dev','source_bytes':1000} for i in range(140)]
  t.source_guard(r)
  for change in ('private','size','duplicate'):
   q=[dict(x) for x in r]
   if change=='private':q[-1]['split']='final'
   if change=='size':q[-1]['source_bytes']=5*1024**2
   if change=='duplicate':q[-1]['id']=q[0]['id']
   with self.assertRaises(ValueError):t.source_guard(q)
 def test_schedule(self):
  for n in (0,999):self.assertEqual(t.plan(n),t.plan(n));self.assertEqual(len(t.plan(n)[0]),4)
  with self.assertRaises(ValueError):t.plan(1000)
 def test_budget(self):
  t.budget(time.time()+100,60)
  with self.assertRaises(TimeoutError):t.budget(time.time()+10,60)
 def test_frozen_rng(self):
  torch.set_num_threads(1);g,d=t.a.models();g.eval().requires_grad_(False);d.eval().requires_grad_(False)
  h=t.c.tensor_hash(g),t.c.tensor_hash(d);t.a.sample(g,[1,2])
  self.assertEqual(h,(t.c.tensor_hash(g),t.c.tensor_hash(d)));self.assertFalse(set(t.a.PILOT)&set(t.a.HELD))
 def test_copy_privacy(self):
  im=Image.new('RGB',(128,128),'white');q=t.nearest(im,[np.array(im,dtype=np.int16)],[t.dhash(im)])
  self.assertTrue(q['near_copy_gate_fail']);self.assertTrue(all(isinstance(x,(bool,int,float)) for x in q.values()))
if __name__=='__main__':unittest.main()
