import unittest,torch
import foreground_core as f
class ForegroundTests(unittest.TestCase):
 def test_blank_finite_and_mean_one(self):
  target=torch.ones(2,3,64,64);w,m,c=f.weights(target)
  self.assertTrue(torch.isfinite(w).all());self.assertTrue(torch.allclose(w.mean((1,2,3)),torch.ones(2)))
  self.assertTrue((m==0).all());self.assertTrue((c==0).all())
  self.assertTrue(torch.allclose(w,torch.ones_like(w)))
 def test_formula_and_fg_signal(self):
  x=torch.ones(2,3,64,64);x[0,:,20:30,20:30]=-1;x[1,:,10:40,10:40]=-.5
  w,m,coverage=f.weights(x);self.assertTrue(torch.allclose(w.mean((1,2,3)),torch.ones(2),atol=1e-6))
  rgb=((x+1)/2).clamp(0,1);mask=torch.nn.functional.max_pool2d(((.95-rgb.min(1,keepdim=True).values)/.15).clamp(0,1),3,1,1);mass=mask.mean((1,2,3),keepdim=True).clamp(.05,.5)
  ref=(.5*mask/mass+.5*(1-mask)/(1-mass)).clamp(.5,8);ref=ref/ref.mean((1,2,3),keepdim=True)
  self.assertTrue(torch.equal(m,mask));self.assertTrue(torch.allclose(w,ref));self.assertTrue(torch.all(w[0,:,25,25]>w[0,:,0,0]))
  pred=x.clone().requires_grad_();pred.data[0,:,25,25]+=1;pred.data[0,:,0,0]-=1
  loss=f.loss(pred,x);loss.backward();self.assertGreater(float(pred.grad[0,:,25,25].abs().sum()),float(pred.grad[0,:,0,0].abs().sum()))
 def test_control_report_provenance(self):
  import hashlib,copy
  hashes=[f'{i:064x}' for i in range(600)]
  digest=hashlib.sha256(('\n'.join(hashes)+'\n').encode()).hexdigest()
  q=dict(schema='synthesis-uria-origin-turntable-control-v1',run_id=51438946762,checkpoint=dict(arm='A',steps=600,classes=['chair','lamp'],initial_tensor_hash='a'*64,sha256='b'*64,decoder_unchanged=True,decoder_file_sha256='d'*64,frozen_decoder_tensor_hash='e'*64),training=dict(complete_fixed600=True),shared_inputs=dict(count=600,all_equal_between_original_arms=True,ordered_newline_sha256=digest,sha256_by_update=hashes))
  self.assertEqual(len(f.verify_control(q,'a'*64,'b'*64,digest,'d'*64)),600)
  for change in ('steps','init','short','digest','equal','decoder'):
   bad=copy.deepcopy(q)
   if change=='steps':bad['checkpoint']['steps']=599
   if change=='init':bad['checkpoint']['initial_tensor_hash']='c'*64
   if change=='short':bad['shared_inputs']['sha256_by_update'].pop()
   if change=='digest':bad['shared_inputs']['sha256_by_update'][0]='f'*64
   if change=='equal':bad['shared_inputs']['all_equal_between_original_arms']=False
   if change=='decoder':bad['checkpoint']['decoder_file_sha256']='f'*64
   with self.assertRaises(ValueError):f.verify_control(bad,'a'*64,'b'*64,digest,'d'*64)
 def test_input_hash_rejects_mismatch_before_update(self):
  m=f.c.RGB64Uria();opt=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False);pool=[torch.randn(8,3,64,64),torch.randn(8,3,64,64)];labels=torch.stack([f.c.tokenize('chair'),f.c.tokenize('lamp')]);q=f.c.plan_step(0,8181,8,8)
  h=f.c.tensor_hash(m);before=f.prepare(pool,labels,q)
  with self.assertRaises(ValueError):f.update(m,opt,pool,labels,q,'0'*64)
  self.assertEqual(f.c.tensor_hash(m),h)
  got=f.update(m,opt,pool,labels,q,before['sha'])
  self.assertEqual(got['input_sha256'],before['sha']);self.assertGreater(got['grad_norm'],0)
if __name__=='__main__':unittest.main()
