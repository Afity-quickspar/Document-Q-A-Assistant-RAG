import csv, sys
from statistics import mean

def summarize(path):
    groups={"rag":{}, "closed":{}}
    with open(path,encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            group=groups[row["system"]]
            key=row["id"].strip()
            labels=(row["relevant"],row["unsupported"])
            if not key or key in group or not set(labels)<= {"0","1"}:
                raise ValueError("Expected unique IDs per system and binary labels")
            group[key]=tuple(map(int,labels))
    if not groups["rag"] or groups["rag"].keys()!=groups["closed"].keys():
        raise ValueError("Supply paired ratings for every ID")
    for system,rows in groups.items():
        print(system,len(rows),"relevance, unsupported:",*[mean(v) for v in zip(*rows.values())])
    print("Unsupported reduction (percentage points):",
          100*mean(groups["closed"][i][1]-r[1] for i,r in groups["rag"].items()))

if __name__=="__main__":
    summarize(sys.argv[1])
