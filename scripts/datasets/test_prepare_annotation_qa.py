import importlib.util, tempfile, unittest
from pathlib import Path
from PIL import Image

script=Path(__file__).parent/"prepare_annotation_qa.py"
if not script.exists(): script=Path(__file__).parents[1]/"scripts"/"prepare_annotation_qa.py"
spec=importlib.util.spec_from_file_location("qa",script); qa=importlib.util.module_from_spec(spec); spec.loader.exec_module(qa)

class AnnotationTests(unittest.TestCase):
 def parse(self,line): return qa.parse_annotation(line,Path("sample.txt"),1)
 def test_valid(self): self.assertEqual(self.parse("0 0.5 0.5 0.4 0.2")[2],(0.3,0.4,0.7,0.6))
 def test_rounding_overflow(self): self.assertAlmostEqual(self.parse("4 0.292187 0.342708 0.487500 0.685417")[3][1],5e-7)
 def test_substantial_overflow(self):
  with self.assertRaisesRegex(qa.AnnotationError,"exceed normalized bounds"): self.parse("0 0.1 0.5 0.3 0.2")
 def test_invalid_sizes(self):
  for x in ("0 0.5 0.5 -0.1 0.2","0 0.5 0.5 0.1 0"):
   with self.subTest(x=x):
    with self.assertRaisesRegex(qa.AnnotationError,"positive"): self.parse(x)
 def test_nan_infinity(self):
  for x in ("0 nan 0.5 0.1 0.2","0 0.5 inf 0.1 0.2"):
   with self.subTest(x=x):
    with self.assertRaisesRegex(qa.AnnotationError,"finite"): self.parse(x)
 def test_class_id(self):
  with self.assertRaisesRegex(qa.AnnotationError,"outside 0..5"): self.parse("6 0.5 0.5 0.1 0.2")

class PipelineTests(unittest.TestCase):
 def source(self,root,label=True):
  s=root/"bench"; (s/"images").mkdir(parents=True); (s/"labels").mkdir(); (s/"classes.txt").write_text("\n".join(qa.CLASSES)+"\n"); Image.new("RGB",(32,24)).save(s/"images"/"a.jpg")
  if label: (s/"labels"/"a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
  return s
 def test_missing_label(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaisesRegex(FileNotFoundError,"missing labels"): qa.prepare_annotation_qa(self.source(Path(d),False),Path(d)/"out",1)
 def test_repeat_run(self):
  with tempfile.TemporaryDirectory() as d:
   d=Path(d); s=self.source(d); out=d/"out"; qa.prepare_annotation_qa(s,out,1); qa.prepare_annotation_qa(s,out,1); self.assertTrue((out/"cvat_annotations.zip").is_file())

if __name__=="__main__": unittest.main()
