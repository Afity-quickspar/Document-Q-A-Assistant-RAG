import sys
from rag import Demo, answer
q = " ".join(sys.argv[1:]) or "What does BERT use during pretraining?"
hits = Demo().search(q,3)
print("Offline excerpt search |",q)
print(answer(q,hits))
for i,h in enumerate(hits,1):
    print(f"[{i}] {h['title']} ({h['score']:.3f}) https://arxiv.org/abs/{h['pid']}")
