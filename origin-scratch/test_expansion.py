import os,unittest,tempfile,pathlib,shutil,json
from expansion_lesson import validate
P=pathlib.Path
ROOT=P(__file__).parent
ORIGINAL=P(os.environ.get('ORIGINAL_DATA',ROOT/'original'))
CLEAN=P(os.environ.get('CLEAN_DATA',ROOT/'clean'))
CAND=P(os.environ.get('CANDIDATE_DATA',ROOT/'candidates'))
REVIEW=P(os.environ.get('REVIEW_FILE',ROOT/'visual-review.json'))
class GateTest(unittest.TestCase):
    def test_real_fixed_split(self):
        train,dev,new=validate(ORIGINAL,CLEAN,CAND,REVIEW)
        self.assertEqual((len(train),len(dev),len(new)),(101,12,40))
        self.assertEqual(len({r['id'] for r in train+dev+new}),153)
        self.assertTrue(all(r['split']=='dev' for r in dev))
    def test_review_tamper_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=P(d)/'review.json'
            r=json.loads(REVIEW.read_bytes());r['rows'][0]['decision']='rejected'
            p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):validate(ORIGINAL,CLEAN,CAND,p)
    def test_candidate_tamper_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=P(d)/'c';shutil.copytree(CAND,p)
            x=next((p/'dataset').glob('*.png'));x.write_bytes(b'invalid')
            with self.assertRaises(ValueError):validate(ORIGINAL,CLEAN,p,REVIEW)
if __name__=='__main__':unittest.main()
