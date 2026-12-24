import unittest,torch
import vq_adapt_core as a
import vq_core as v
import scratch_core as c
class AdaptTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_clone_no_kmeans(self):
  torch.manual_seed(7);m=v.model(7);x,y=a.clones(m.state_dict());self.assertEqual(c.tensor_hash(x),c.tensor_hash(y));self.assertEqual(c.tensor_hash(x),c.tensor_hash(m));self.assertTrue(all(p.data_ptr()!=q.data_ptr() for p,q in zip(x.parameters(),y.parameters())))
 def test_shared_schedule(self):
  x,y,h=a.pair_batch(0);self.assertEqual(a.pair_batch(0),(x,y,h));self.assertEqual(len(x),4);self.assertEqual(len(y),4);self.assertTrue(all(0<=i<64 for i in x));self.assertTrue(all(0<=i<128 for i in y));self.assertNotEqual(a.pair_batch(1),(x,y,h))
 def test_grad_exact_objective(self):
  m=v.model(7);x,y=a.clones(m.state_dict());p=torch.rand(4,3,64,64);o=torch.optim.AdamW(x.parameters(),lr=3e-4,foreach=False);q=torch.optim.AdamW(y.parameters(),lr=3e-4,foreach=False)
  with torch.no_grad():expected=float(v.objective(x(p),p))
  ax=a.update(x,o,p);ay=a.update(y,q,p);self.assertAlmostEqual(ax['loss'],expected,places=6);self.assertGreater(ax['grad_norm'],0);self.assertEqual(ax['input_sha256'],ay['input_sha256']);self.assertEqual(c.tensor_hash(x),c.tensor_hash(y))
 def test_manifest(self):
  rows=[]
  for i in range(140):
   h=f'{i+123:08x}';path=f'/spins/original/{h[:2]}/{h}/{h}_06.jpg';rows.append(dict(id=f'r{i:03}',source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com'+path,allowed_path=path,source_bytes=123,source_sha256=f'{i+1:064x}',normalized_sha256=f'{i+201:064x}',source_width=256,source_height=256,crop_box=[0,0,256,256],license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',credit='Amazon.com; source attribution',category='chair',split='train' if i<128 else 'dev',group=f'g{i}',normalization='aspect_pad_114_v1'))
  old=rows[:64]+rows[128:];m=dict(rows=rows,classes=['chair'],a_train_ids=[r['id'] for r in rows[:64]],exclusion_gate=dict(verified=True,registry_sha256=a.REGISTRY,old_private_groups_excluded=True,new_final_groups_excluded=True,new_train_groups_excluded=True))
  self.assertEqual(len(a.validate(m,old,old)),128)
  for bad in (dict(m,rows=rows[:-1]),dict(m,a_train_ids=m['a_train_ids'][:-1]),dict(m,rows=[dict(rows[0],source_bytes=456)]+rows[1:]),dict(m,rows=rows[:128]+[dict(rows[128],source_bytes=456)]+rows[129:]),dict(m,exclusion_gate=dict(m['exclusion_gate'],private_ids=['hidden']))):
   with self.assertRaises(ValueError):a.validate(bad,old,old)
if __name__=='__main__':unittest.main()
