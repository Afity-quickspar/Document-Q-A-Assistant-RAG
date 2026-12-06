import json, tempfile, unittest
from pathlib import Path
from rag import Demo, papers, windows, answer, UNKNOWN
from evaluate import metrics, sample

class Tests(unittest.TestCase):
    def test_demo(self):
        hits=Demo().search("BERT pretraining",3)
        self.assertEqual(hits[0]["pid"],"1810.04805")
        self.assertIn("[1]",answer("q",hits))
    def test_empty(self):
        self.assertEqual(answer("xyz",Demo().search("xyz",3)),UNKNOWN)
    def test_windows(self):
        tok=lambda s,**kw:dict(offset_mapping=[(i,i+1) for i in range(len(s))])
        self.assertEqual(list(windows("abcdefg",tok,4,1)),["abcd","defg"])
        with self.assertRaises(ValueError):
            list(windows("x",tok,1,1))
    def test_filter(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"a"
            f.write_text("\n".join(json.dumps(dict(id=i,title="T",categories=c,abstract=" a  b "))
                for i,c in [("0","cs.CV"),("1","cs.CV cs.CL"),("1","cs.AI"),("2","cs.AI")]))
            self.assertEqual(list(papers(f,2)),[("1","T","a b"),("2","T","a b")])
    def test_refs(self):
        hits=Demo().search("BERT",1)
        for s in ("yes [2]","no","text [0]","yes [1]"):
            mock=type("Fake",(),{"invoke":lambda self,data:s})()
            self.assertEqual(answer("q",hits,mock),s if s=="yes [1]" else UNKNOWN)
    def test_scoring(self):
        self.assertEqual(metrics("The moon. [1]",["moon"])["em"],1)
        self.assertAlmostEqual(metrics("blue sky",["sky"])["f1"],2/3)
        self.assertEqual(metrics(UNKNOWN,[])["correct_refusal"],1)
        self.assertEqual(metrics("yes",[])["false_answer"],1)
    def test_split(self):
        data=dict(data=[dict(title=str(i),paragraphs=[dict(context=str(i),qas=[
            dict(id=str(i)+str(b),question="?",answers=[] if b else [dict(text="x")],
                 is_impossible=b) for b in (True,False)])]) for i in range(8)])
        a,b=[sample(data,s,4) for s in ("tune","test")]
        self.assertFalse(set(a[0]) & set(b[0]))
        self.assertEqual(sum(bool(x["gold"]) for x in a[1]),2)
