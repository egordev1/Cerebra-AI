import unittest,torch
import parameterization_core as p
import scratch_core as c
class ParameterTests(unittest.TestCase):
 def test_oracle_and_terminal(self):
  for dtype,tol in [(torch.float64,1e-10),(torch.float32,2e-5)]:
   x=torch.linspace(-.8,.8,48,dtype=dtype).reshape(1,3,4,4);e=torch.randn(x.shape,generator=torch.Generator().manual_seed(7),dtype=dtype)
   for tv in (0,250,500,850,999):
    a=c.schedule().to(dtype)[tv];xt,v=p.forward_pair(x,e,a)
    xhat,ehat=p.v_inverse(xt,v,a)
    self.assertTrue(torch.allclose(xhat,x,atol=tol,rtol=tol));self.assertTrue(torch.allclose(ehat,e,atol=tol,rtol=tol))
    for prev in (c.schedule().to(dtype)[max(0,tv-1)],torch.tensor(1.,dtype=dtype)):
     aa=p.ddim(xt,x,a,prev,'A');bb=p.ddim(xt,v,a,prev,'B')
     expect=prev.sqrt()*x+(1-prev).sqrt()*e
     self.assertTrue(torch.isfinite(aa).all() and torch.isfinite(bb).all())
     self.assertTrue(torch.allclose(aa,expect,atol=tol,rtol=tol));self.assertTrue(torch.allclose(bb,expect,atol=tol,rtol=tol))
 def test_clone_linear(self):
  a,b=p.models(421);self.assertEqual(c.tensor_hash(a),c.tensor_hash(b));self.assertTrue(all(x.data_ptr()!=y.data_ptr() for x,y in zip(a.parameters(),b.parameters())))
  with torch.no_grad():a.out[-1].weight.zero_();a.out[-1].bias.fill_(2.)
  x=torch.zeros(1,3,64,64);t=torch.tensor([500]);ids=c.tokenize('chair')[None]
  self.assertTrue(torch.equal(a(x,t,ids),torch.ones_like(x)*2))
 def test_same_input_target_only(self):
  q=c.plan_step(0,8181,24,24);pool=[torch.zeros(24,3,64,64),torch.ones(24,3,64,64)];ids=torch.stack([c.tokenize('chair'),c.tokenize('lamp')]);z=p.prepare(pool,ids,q)
  self.assertTrue(torch.equal(z['x0'],z['target_A']));self.assertFalse(torch.equal(z['target_A'],z['target_B']));self.assertEqual(z['input_hash'],p.prepare(pool,ids,q)['input_hash'])
 def test_matched_actual_gradient(self):
  torch.set_num_threads(1);a,b=p.models(421);q=c.plan_step(0,8181,24,24)
  pool=[torch.zeros(24,3,64,64),torch.ones(24,3,64,64)];ids=torch.stack([c.tokenize('chair'),c.tokenize('lamp')]);z=p.prepare(pool,ids,q)
  with torch.no_grad():self.assertTrue(torch.equal(a(z['xt'],z['t'],z['ids']),b(z['xt'],z['t'],z['ids'])))
  aa=p.update(a,torch.optim.AdamW(a.parameters(),lr=3e-4,foreach=False),z,'A')
  bb=p.update(b,torch.optim.AdamW(b.parameters(),lr=3e-4,foreach=False),z,'B')
  self.assertEqual(aa['input_sha256'],bb['input_sha256']);self.assertNotEqual(aa['target_sha256'],bb['target_sha256'])
  self.assertGreater(aa['grad_norm'],0);self.assertGreater(bb['grad_norm'],0)
  self.assertNotEqual(c.tensor_hash(a),c.tensor_hash(b))
 def test_noise_sampler(self):
  torch.set_num_threads(1);a,b=p.models(421);d=c.freeze_decoder(c.UriaResidualAE())
  for arm,m in [('A',a),('B',b)]:
   x=p.sample(m,d,'lamp',9,arm,steps=2);y=p.sample(m,d,'lamp',9,arm,steps=2)
   self.assertEqual(tuple(x.shape),(1,3,128,128));self.assertTrue(torch.equal(x,y));self.assertTrue(torch.isfinite(x).all())
if __name__=='__main__':unittest.main()
