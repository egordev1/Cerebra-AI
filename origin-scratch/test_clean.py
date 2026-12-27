import os, unittest, pathlib, tempfile, shutil
from clean_lesson import validated_rows
ROOT=pathlib.Path(__file__).parent
PRIOR=pathlib.Path(os.environ.get("PRIOR_DATA",ROOT/"prior"))
REJECTIONS=pathlib.Path(os.environ.get("REJECTION_LIST",ROOT/"rejections.csv"))
class DataGate(unittest.TestCase):
    def test_real_clean_split_preserved(self):
        train,dev,excluded=validated_rows(PRIOR,REJECTIONS)
        self.assertEqual((len(train),len(dev),len(excluded)),(101,12,31))
        self.assertFalse({r['id'] for r in train+dev}&excluded)
        self.assertTrue(all(r['split']=='train' for r in train))
        self.assertTrue(all(r['split']=='dev' for r in dev))
    def test_omitting_a_rejection_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'r.csv'
            p.write_text('\n'.join((REJECTIONS).read_text().splitlines()[:-1])+'\n')
            with self.assertRaises(ValueError): validated_rows(PRIOR,p)
    def test_corrupt_image_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'p';shutil.copytree(PRIOR,p)
            image=next((p/'dataset').glob('*.png'));image.write_bytes(b'bad')
            with self.assertRaises(ValueError): validated_rows(p,REJECTIONS)
if __name__=='__main__':unittest.main()
