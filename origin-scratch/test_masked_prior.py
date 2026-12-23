import unittest,torch
import masked_prior_core as p
import scratch_core as c
class MaskedTest(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_schedule_mask_counts(self):
  ix,m,h=p.plan(0);iy,n,j=p.plan(0);self.assertEqual(ix,iy);self.assertTrue(torch.equal(m,n));self.assertEqual(h,j);self.assertEqual(sorted(m.sum(1).tolist()),[64,128,192,256]);self.assertFalse(torch.equal(m,p.plan(1)[1]))
 def test_same_target_sites_absence(self):
  t=torch.arange(256).repeat(4,1)%64;_,mask,_=p.plan(0);a,b=p.inputs(t,mask)
  self.assertEqual(a.shape,(4,257));self.assertEqual(b.shape,(4,258));self.assertTrue(torch.equal(a[:,2:],t[:,:-1]));self.assertTrue((b[:,2:][mask]==p.MASK).all());self.assertTrue(torch.equal(b[:,2:][~mask],t[~mask]))
  self.assertEqual(p.loss_sites(torch.randn(4,257,64),mask,'A').shape,p.loss_sites(torch.randn(4,258,64),mask,'B').shape)
 def test_clone_and_context(self):
  a,b=p.models(421);self.assertEqual(c.tensor_hash(a),c.tensor_hash(b));self.assertTrue(all(x.data_ptr()!=y.data_ptr() for x,y in zip(a.parameters(),b.parameters())))
  x=torch.zeros(1,258,dtype=torch.long);x[:,0]=64;x[:,1]=66;y=x.clone();y[:,-1]=2
  with torch.no_grad():u=a(x[:,:257]);z=a(y[:,:257]);self.assertTrue(torch.equal(u,z));v=b(x);w=b(y);self.assertGreater(float((v[:,2]-w[:,2]).abs().max()),1e-6)
 def test_causal_future(self):
  a,b=p.models(421);x=torch.randint(64,(1,257));y=x.clone();y[:,40:]=torch.randint(64,(1,217))
  with torch.no_grad():self.assertTrue(torch.allclose(a(x)[:,:40],a(y)[:,:40],atol=1e-6,rtol=0))
 def test_grad_and_refinement(self):
  a,b=p.models(421);t=torch.randint(64,(4,256));_,m,_=p.plan(0);seq,seqb=p.inputs(t,m)
  aa=p.update(a,torch.optim.AdamW(a.parameters(),lr=3e-4,foreach=False),seq,t,m,'A')
  bb=p.update(b,torch.optim.AdamW(b.parameters(),lr=3e-4,foreach=False),seqb,t,m,'B')
  self.assertEqual(aa['target_count'],bb['target_count']);self.assertGreater(aa['grad_norm'],0);self.assertGreater(bb['grad_norm'],0)
  x,trace=p.sample_masked(b,[1,2],return_trace=True);y,trace2=p.sample_masked(b,[1,2],return_trace=True)
  self.assertTrue(torch.equal(x,y));self.assertEqual(tuple(x.shape),(2,256));self.assertTrue((x<64).all());self.assertTrue((trace[0]==p.MASK).all())
  for i in range(1,9):
   self.assertTrue(((trace[i]!=p.MASK).sum(1)==32*i).all());old=trace[i-1]!=p.MASK;self.assertTrue(torch.equal(trace[i][old],trace[i-1][old]))
  self.assertEqual(tuple(p.sample_causal(a,[1,2],steps=8).shape),(2,8));self.assertFalse(set(p.PILOT)&set(p.HELD));self.assertFalse(set(p.PILOT)&set(range(31521,31529)))
if __name__=='__main__':unittest.main()
