import unittest,torch
import matched_diversity_core as m
import scratch_core as c
import diversity_core as f
class MatchedTest(unittest.TestCase):
 def test_shared_schedule(self):
  for n in (0,1,599):
   a,b=m.pair(n)
   for k in ('flips','timesteps','noise','drop'):
    self.assertIs(a[k],b[k])
   self.assertEqual(f.schedule_sha(a),f.schedule_sha(b))
   self.assertEqual(f.schedule_sha(a),f.schedule_sha(c.plan_step(n,8181,12,8)))
 def test_input_components_repeat(self):
  a,b=m.pair(0);labels=torch.stack([c.tokenize('chair'),c.tokenize('lamp')]);p=[torch.zeros(12,3,64,64),torch.zeros(8,3,64,64)];q=[torch.ones(24,3,64,64),torch.ones(24,3,64,64)]
  va=m.components(p,labels,a); vb=m.components(q,labels,b)
  self.assertEqual(va,m.components(p,labels,a));self.assertNotEqual(va['target'],vb['target']);self.assertNotEqual(va['noisy'],vb['noisy']);self.assertEqual(va['condition'],vb['condition'])
 def test_seeds_disjoint(self):
  self.assertEqual(tuple(m.PILOT),tuple(range(31201,31209)));self.assertFalse(set(m.PILOT)&set(m.FINAL))
if __name__=='__main__':unittest.main()
