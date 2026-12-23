import unittest,torch,copy
import chair_codec_generalization as g
import vq_core as v
import scratch_core as c
def fixture():
 rows=[];subtypes={}
 for i in range(12):
  x=f'{i+100:08x}';path=f'/spins/original/{x[:2]}/{x}/{x}_06.jpg';cl='chair';rid=f'r{i}'
  rows.append(dict(id=rid,source_url='https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com'+path,allowed_path=path,source_bytes=123,source_sha256=f'{i+1:064x}',normalized_sha256=f'{i+41:064x}',source_width=256,source_height=256,crop_box=[0,0,256,256],license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',credit='Amazon.com; source attribution',category=cl,split='dev',group='g'+str(i),normalization='aspect_pad_114_v1'))
  subtypes[rid]='chair'
 return dict(rows=rows,classes=['chair'],subtypes=subtypes,exclusion_gate=dict(verified=True,registry_sha256='a'*64,old_private_groups_excluded=True,new_final_groups_excluded=True,new_train_groups_excluded=True))
class GeneralizationTests(unittest.TestCase):
 def test_manifest_strict(self):
  m=fixture();self.assertTrue(g.validate(m,[]))
  for bad in [dict(m,rows=[]),dict(m,rows=m['rows'][:-1]),dict(m,rows=[dict(m['rows'][0],split='train')]+m['rows'][1:]),dict(m,rows=[dict(m['rows'][0],source_sha256='bad')]+m['rows'][1:]),dict(m,subtypes=dict(m['subtypes'],r2='floor')),dict(m,exclusion_gate=dict(m['exclusion_gate'],private_ids=['hidden'])),dict(m,exclusion_gate=dict(m['exclusion_gate'],new_train_groups_excluded=False))]:
   with self.assertRaises(ValueError):g.validate(bad,[])
  with self.assertRaises(ValueError):g.validate(m,[m['rows'][0]])
 def test_public_key_excludes_source_metadata(self):
  r=fixture()['rows'][0];key=g.reconstruction_key('VQ','chair','chair',0,'a'*64)
  self.assertEqual(set(key),{'file','cl','arm','subtype','index','sha256'})
  self.assertNotIn(r['id'],str(key));self.assertNotIn('source_url',key)
 def test_blind_24_three_sheets(self):
  sheets=g.blind_order(24);self.assertEqual([len(s) for s in sheets],[8,8,8]);self.assertEqual(sorted(x for s in sheets for x in s),list(range(24)))
  with self.assertRaises(ValueError):g.blind_order(48)
 def test_numeric(self):
  x=torch.rand(1,3,128,128);a=g.metrics(x,x);self.assertAlmostEqual(a['ssim'],1,places=5);self.assertEqual(a['edge_mae'],0);self.assertGreater(a['psnr_db'],100)
  occ={'active':32,'largest_fraction':.4};a=dict(psnr_db=22.,ssim=.8,edge_mae=.1);b=dict(psnr_db=21.,ssim=.8,edge_mae=.1);self.assertTrue(g.numeric_gate(a,b,occ));self.assertFalse(g.numeric_gate(dict(a,psnr_db=21.9),b,occ));self.assertFalse(g.numeric_gate(a,b,dict(occ,active=31)))
 def test_frozen_roundtrip(self):
  torch.set_num_threads(1);m=v.model(421).eval().requires_grad_(False);d=c.freeze_decoder(c.UriaResidualAE());pal=v.palette(torch.rand(2,3,64,64));x=torch.rand(1,3,128,128);before=(c.tensor_hash(m),c.tensor_hash(d),pal.clone())
  a=g.reconstruct(m,d,pal,x);b=g.reconstruct(m,d,pal,x)
  self.assertTrue(all(torch.equal(a[k],b[k]) for k in ('VQ','Palette','ids')));self.assertEqual(tuple(a['VQ'].shape),(1,3,128,128));self.assertEqual(tuple(a['ids'].shape),(1,16,16));self.assertEqual(before[:2],(c.tensor_hash(m),c.tensor_hash(d)));self.assertTrue(torch.equal(before[2],pal))
if __name__=='__main__':unittest.main()
