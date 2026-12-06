"""Evaluate SQuAD v2 dev in a separate index. Generation is opt-in."""
import argparse, json, random, re, string, os
from collections import Counter
from pathlib import Path
from statistics import mean
from rag import Dense, answer, generator, UNKNOWN

def sample(data,split,n):
    articles = list(data["data"])
    random.Random(42).shuffle(articles)
    cut = len(articles)//2
    subset = articles[:cut] if split=="tune" else articles[cut:]
    docs, groups = [], [[],[]]
    for a in subset:
        for p in a["paragraphs"]:
            pid = str(len(docs))
            docs.append((pid,a["title"],p["context"]))
            for q in p["qas"]:
                groups[int(q["is_impossible"])].append(dict(id=q["id"],pid=pid,
                    question=q["question"],gold=[x["text"] for x in q["answers"]]))
    rng = random.Random(17)
    rows = rng.sample(groups[0],n//2)+rng.sample(groups[1],n//2)
    rng.shuffle(rows)
    return docs,rows

def normalize(s):
    s=s.lower().translate(str.maketrans("","",string.punctuation))
    return re.sub(r"\b(a|an|the)\b"," ",s).split()

def metrics(pred,gold):
    abstain = pred.strip()==UNKNOWN
    if not gold:
        return dict(correct_refusal=int(abstain),false_answer=int(not abstain))
    a=normalize(re.sub(r"\[\d+\]","",pred))
    def score(g):
        b=normalize(g)
        common=sum((Counter(a)&Counter(b)).values())
        return (int(a==b),2*common/(len(a)+len(b)) if a or b else 1)
    pairs=[score(g) for g in gold]
    return dict(em=max(x for x,y in pairs) if not abstain else 0,
                f1=max(y for x,y in pairs) if not abstain else 0,missed=int(abstain))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dev")
    p.add_argument("output")
    p.add_argument("--split",choices=["tune","test"],default="tune")
    p.add_argument("--sizes",type=int,nargs="+",default=[96,160,224])
    p.add_argument("--ks",type=int,nargs="+",default=[1,3,5])
    p.add_argument("--n",type=int,default=200)
    p.add_argument("--generate",action="store_true")
    a=p.parse_args()
    if a.n<2 or a.n%2 or min(a.ks)<1 or min(a.sizes)<=32:
        p.error("Use an even positive n, k >= 1, size > 32")
    if (a.generate or a.split=="test") and len(a.sizes)*len(a.ks)!=1:
        p.error("Specify one --sizes and one --ks for test or generation")
    docs,rows=sample(json.loads(Path(a.dev).read_text(encoding="utf8")),a.split,a.n)
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=False)
    (out/"settings.json").write_text(json.dumps(dict(vars(a),model=os.getenv("CLAUDE_MODEL"))))
    llm=generator() if a.generate else None
    summary=[]
    for size in a.sizes:
        db=Dense(out/f"index-{size}",True)
        db.build(docs,size,32)
        results={k:[] for k in a.ks}
        with (out/f"rows-{size}.jsonl").open("w",encoding="utf8") as log:
            for row in rows:
                q=row["question"]
                hits=db.search(q,max(a.ks))
                for k in results:
                    top=hits[:k]
                    scores={}
                    if row["gold"]:
                        scores["hit"]=int(any(h["pid"]==row["pid"] for h in top))
                        scores["span"]=int(any(h["pid"]==row["pid"] and
                            any(g in h["text"] for g in row["gold"]) for h in top))
                    record=dict(row,k=k,hits=top)
                    if llm:
                        for name,base in [("rag",False),("closed",True)]:
                            pred=answer(q,[] if base else top,llm,base,True)
                            record[name]=pred
                            scores.update({name+"_"+m:v for m,v in metrics(pred,row["gold"]).items()})
                    results[k].append(scores)
                    print(json.dumps(dict(record,scores=scores)),file=log,flush=True)
        for k,items in results.items():
            values={key:mean(r[key] for r in items if key in r) for key in set().union(*items)}
            summary.append(dict(size=size,k=k,**values))
            print(summary[-1])
    (out/"summary.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
