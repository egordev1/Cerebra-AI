import unittest,torch
import diversity_core as d
class DiversityTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_schedule_exact_old_and_indices_valid(self):
  for n in range(10):
   old=d.c.plan_step(n,8181,12,8);new=d.new_plan(n,24,24)
   self.assertEqual(d.schedule_sha(old),d.schedule_sha(new))
   for k in ('flips','timesteps','noise','drop'):self.assertTrue(torch.equal(old[k],new[k]))
   self.assertTrue(((new['indices']>=0)&(new['indices']<24)).all())
   self.assertTrue(torch.equal(new['indices'],d.new_plan(n,24,24)['indices']))
  self.assertTrue(any(not torch.equal(d.c.plan_step(n,8181,12,8)['indices'],d.new_plan(n,24,24)['indices']) for n in range(10)))
 def test_new_pool_must_keep_schedule_digest(self):
  q=d.new_plan(4,24,24);q['noise'][0,0,0,0]+=1
  with self.assertRaises(ValueError):d.assert_schedule(4,q)
 def test_exact_initial_and_plain_mae(self):
  a,b=d.c.matched_models(421);self.assertEqual(d.c.tensor_hash(a),d.c.tensor_hash(b))
  xx=torch.randn(2,3,64,64);yy=torch.randn_like(xx)
  self.assertTrue(torch.equal(d.plain_loss(xx,yy),torch.nn.functional.l1_loss(xx,yy)))
 def test_expanded_gate_old_rows_unchanged(self):
  old=[];new=[]
  for cl in ('chair','lamp'):
   for sp,n in [('train',12 if cl=='chair' else 8),('dev',4)]:
    for i in range(n):old.append(dict(id=f'{cl}-{sp}-{i}',category=cl,split=sp,group=f'{cl}-{sp}-{i}'))
   for sp,n in [('train',24),('dev',8)]:
    for i in range(n):new.append(dict(id=f'{cl}-{sp}-{i}',category=cl,split=sp,group=f'{cl}-{sp}-{i}'))
  meta=dict(group_counts={'chair':8,'lamp':8},registry_sha256='a'*64,verified=True)
  d.validate_expansion(old,new,meta)
  with self.assertRaises(ValueError):d.validate_expansion(old,new[:-1],meta)
  with self.assertRaises(ValueError):d.validate_expansion(old,[dict(new[0],split='dev')]+new[1:],meta)
  with self.assertRaises(ValueError):d.validate_expansion(old,new,dict(meta,group_counts={'chair':8,'lamp':7}))
if __name__=='__main__':unittest.main()
