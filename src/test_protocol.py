import unittest
from protocol import audit_manifest, validation_days, macro_f1, validation_threshold, sample_frames

class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for split,src,cams in [
            ("train","PKLot",["UFPR04","UFPR05"]),("val","PKLot",["UFPR04","UFPR05"]),
            ("test","PKLot",["PUC"]),("external","CNR-EXT",[f"{i:02}" for i in range(1,10)])]:
            for cam in cams:
                for i in (0,1):
                    self.rows.append(dict(source=src, camera_id=cam, split=split, day=split,
                                          frame_id="1", space_id=str(i), label=i))

    def test_valid(self):
        self.assertEqual(audit_manifest(self.rows)["test"]["1"],1)
    def test_leak(self):
        self.rows[4]["day"]="train"
        self.rows[4]["frame_id"]="2"
        with self.assertRaises(ValueError): audit_manifest(self.rows)
    def test_duplicate(self):
        with self.assertRaises(ValueError): audit_manifest(self.rows+self.rows[:1])
    def test_missing_class(self):
        with self.assertRaises(ValueError): audit_manifest([r for r in self.rows if r["split"]!="test" or r["label"]])
    def test_days(self):
        d=list(map(str,range(11)))
        self.assertEqual(len(validation_days(d)),3)
        self.assertEqual(validation_days(d),validation_days(d[::-1]+d))
    def test_sampling(self):
        frames=[dict(r,weather="S",n=2) for r in self.rows[:4:2]]
        self.assertEqual(sample_frames(frames,1),sample_frames(frames[::-1],1))
        self.assertEqual(len(sample_frames(frames,1)),2)
    def test_f1(self):
        self.assertAlmostEqual(macro_f1([0,1,1],[0.2,0.2,0.5],0.5),2/3)
        self.assertEqual(macro_f1([0,0],[0,0],.5),.5)
    def test_threshold(self):
        self.assertEqual(validation_threshold([0,1],[.1,.9]),.5)
        self.assertEqual(validation_threshold([0,1],[.6,.65]),.61)

if __name__=="__main__":
    unittest.main()
