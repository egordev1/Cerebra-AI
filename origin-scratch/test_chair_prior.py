import unittest,torch
import chair_prior_core as q
import prior_core as p
import scratch_core as c
class ChairPriorTest(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_manifest(self):
  rows=[]
  for i in range(76):
   a=f'{i+123:08x}';path=f'/spins/original/{a[:2]}/{a}/{a}_06.jpg';rows.append(dict(id=f'r{i:02}',source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com'+path,allowed_path=path,source_bytes=123,source_sha256=f'{i+1:064x}',normalized_sha256=f'{i+101:064x}',source_width=256,source_height=256,crop_box=[0,0,256,256],license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',credit='Amazon.com; source attribution',category='chair',split='train' if i<64 else 'dev',group=f'g{i}',normalization='aspect_pad_114_v1'))
  old=rows[:24];dev=rows[64:];m=dict(rows=rows,classes=['chair'],a_train_ids=[r['id'] for r in old],exclusion_gate=dict(verified=True,registry_sha256=q.REGISTRY,old_private_groups_excluded=True,new_final_groups_excluded=True,new_train_groups_excluded=True))
  self.assertTrue(q.validate(m,old,dev))
  for bad in (dict(m,rows=rows[:-1]),dict(m,a_train_ids=m['a_train_ids'][:-1]),dict(m,rows=[dict(rows[0],source_bytes=456)]+rows[1:]),dict(m,rows=rows[:64]+[dict(rows[64],source_bytes=456)]+rows[65:]),dict(m,exclusion_gate=dict(m['exclusion_gate'],private_ids=['hidden']))):
   with self.assertRaises(ValueError):q.validate(bad,old,dev)
 def test_schedule(self):
  a,b,h=q.pair_batch(0);a2,b2,h2=q.pair_batch(0)
  self.assertEqual((a,b,h),(a2,b2,h2));self.assertTrue(all(0<=i<24 for i in a));self.assertTrue(all(0<=i<64 for i in b));self.assertEqual(len(a),4);self.assertNotEqual(q.pair_batch(1),(a,b,h))
 def test_clone_shared_init(self):
  a,b=q.models(421);self.assertEqual(c.tensor_hash(a),c.tensor_hash(b));self.assertTrue(all(x.data_ptr()!=y.data_ptr() for x,y in zip(a.parameters(),b.parameters())))
 def test_real_synthetic_grad(self):
  a,b=q.models(421);target=torch.randint(64,(4,256));seq,t=p.teacher(target,torch.zeros(4,dtype=torch.long));r=q.update(a,torch.optim.AdamW(a.parameters(),lr=3e-4,foreach=False),seq,t);s=q.update(b,torch.optim.AdamW(b.parameters(),lr=3e-4,foreach=False),seq,t)
  self.assertEqual(r['input_sha256'],s['input_sha256']);self.assertGreater(r['grad_norm'],0);self.assertEqual(c.tensor_hash(a),c.tensor_hash(b))
 def test_seed_pair(self):
  a,b=q.models(421);x=p.sample(a,[0]*8,list(q.PILOT),steps=8);y=p.sample(b,[0]*8,list(q.PILOT),steps=8);self.assertTrue(torch.equal(x,y));self.assertFalse(set(q.PILOT)&set(q.HELD))
 def test_public_key(self):
  k=q.output_key('A',31501,'a'*64,17,5.,3);self.assertEqual(set(k),{'arm','seed','file','sha256','nearest_train_grid_hamming','nearest_train_rgb128_mae','nearest_train_dhash_hamming','exact_train_grid_copy','exact_train_rgb128_copy'})
if __name__=='__main__':unittest.main()
