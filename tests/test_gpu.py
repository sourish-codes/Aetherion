import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from native import Native
from benchmark import LABS,run
import torch

@unittest.skipUnless(torch.cuda.is_available(),"Real CUDA GPU required")
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.native=Native()
    @classmethod
    def tearDownClass(cls):cls.native.close()
    def test_boundary_sizes(self):
        for size in ("small","large"):
            for lab in LABS:
                with self.subTest(size=size,lab=lab):
                    result=run(self.native,lab,size,5)
                    self.assertTrue(result["verified"],result)
                    self.assertTrue(all(x["median_ms"]>0 for x in result["results"]))
    def test_reject_unbounded_work(self):
        for args in (("gemm","huge",5),("gemm","small",999),("unknown","small",5)):
            with self.subTest(args=args),self.assertRaises(ValueError):run(self.native,*args)
if __name__=="__main__":unittest.main()
