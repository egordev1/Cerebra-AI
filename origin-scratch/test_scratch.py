import unittest, tempfile, pathlib, hashlib, json
from unittest.mock import patch
import torch
from PIL import Image
import scratch_core as c
class ScratchTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_schedule_matched_balanced(self):
  a=c.plan_step(0,8181,8,9); b=c.plan_step(0,8181,8,9)
  for k in ('indices','flips','timesteps','noise','drop'):self.assertTrue(torch.equal(a[k],b[k]))
  for n in range(10):
   q=c.plan_step(n,8181,8,9);t=q['timesteps']; self.assertEqual(len(q['indices']),2)
   self.assertTrue(((t>=650)&(t<1000)).all() if n%5<2 else ((t>=250)&(t<650)).all() if n%5<4 else ((t>=0)&(t<250)).all())
  self.assertFalse(torch.equal(a['noise'],c.plan_step(1,8181,8,9)['noise']))
 def test_init_clone_and_frozen_decoder(self):
  a,b=c.matched_models(421);self.assertEqual(c.tensor_hash(a),c.tensor_hash(b))
  self.assertTrue(all(x.data_ptr()!=y.data_ptr() for x,y in zip(a.parameters(),b.parameters())))
  d=c.freeze_decoder(c.UriaResidualAE());self.assertFalse(any(p.requires_grad for p in d.parameters()))
 def test_one_variable_loss_and_gradients(self):
  a,b=c.matched_models(421);q=c.plan_step(0,8181,8,9);x=torch.randn(2,3,64,64);ids=torch.stack([c.tokenize('chair'),c.tokenize('lamp')])
  y=a(x,q['timesteps'],ids);z=b(x,q['timesteps'],ids);self.assertTrue(torch.equal(y,z))
  aa=c.objective(y,x,'A');bb=c.objective(z,x,'B')
  lo=torch.nn.functional.avg_pool2d(z,4);tar=torch.nn.functional.avg_pool2d(x,4)
  self.assertTrue(torch.allclose(bb,aa+.25*torch.nn.functional.l1_loss(lo,tar)+.1*c.edge(lo,tar)))
  aa.backward();bb.backward()
  self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in a.parameters()))
  self.assertGreater(sum(float(p.grad.abs().sum()) for p in a.parameters() if p.grad is not None),0)
 def test_matched_step_shared_input_and_different_update(self):
  a,b=c.matched_models(421);pool=[torch.randn(8,3,64,64),torch.randn(9,3,64,64)];labels=torch.stack([c.tokenize('chair'),c.tokenize('lamp')])
  qa=c.plan_step(0,8181,8,9);qb=c.plan_step(0,8181,8,9)
  oa=torch.optim.AdamW(a.parameters(),lr=3e-4,foreach=False);ob=torch.optim.AdamW(b.parameters(),lr=3e-4,foreach=False)
  ra=c.update(a,oa,pool,labels,qa,'A');rb=c.update(b,ob,pool,labels,qb,'B')
  self.assertEqual(ra['input_sha256'],rb['input_sha256']);self.assertNotEqual(c.tensor_hash(a),c.tensor_hash(b))
  self.assertGreater(ra['grad_norm'],0);self.assertGreater(rb['grad_norm'],0)
 def test_sampler_only_noise(self):
  a,_=c.matched_models(421);d=c.freeze_decoder(c.UriaResidualAE())
  u=c.sample(a,d,'chair',442,steps=2);v=c.sample(a,d,'chair',442,steps=2)
  self.assertEqual(tuple(u.shape),(1,3,128,128));self.assertTrue(torch.equal(u,v));self.assertTrue(torch.isfinite(u).all())
  self.assertFalse(torch.equal(u,c.sample(a,d,'chair',443,steps=2)))
 def test_bad_manifest_fail_closed(self):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td);rows=[]
   for split,count in [('train',8),('dev',4),('audit',4)]:
    for label in ('chair','lamp'):
     for n in range(count):
      ident=f'{split}-{label}-{n}';p=root/(ident+'.png');Image.new('RGB',(128,128),(len(rows),3,5)).save(p);h=hashlib.sha256(p.read_bytes()).hexdigest()
      rows.append(dict(id=ident,category=label,split=split,group=ident,source_sha256=h,normalized_sha256=h,license='CC BY 4.0',credit='Synthetic fixture',source_url='https://example.invalid/'+ident,normalized_path=p.name,source_path=p.name))
   c.validate(rows,root,('chair','lamp'))
   for broken in (rows[:-1], [dict(r,group=rows[0]['group']) if i==8 else r for i,r in enumerate(rows)], [dict(r,normalized_sha256='0'*64) if i==0 else r for i,r in enumerate(rows)]):
    with self.assertRaises((ValueError,AssertionError)):c.validate(broken,root,('chair','lamp'))
if __name__=='__main__':unittest.main()
