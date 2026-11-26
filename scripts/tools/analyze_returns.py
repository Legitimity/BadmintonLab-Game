import json, os, sys
from collections import Counter
for f in sys.argv[1:]:
    if not os.path.exists(f+".json"): print(f,"pending"); continue
    d=json.load(open(f+".json")); P=[p for p in d["ret_pairs"] if p["role"]=="receive"]
    print("==",f,"touched receive rallies",len(P), "| receive n", d["receive"]["rallies"], "won", d["receive"]["won"], "lost", d["receive"]["lost"])
    def cls(p):
        x,y=p["ret"]
        if x!=x: return "nan"
        if x<0: return "own-half"
        if x>6.7 or abs(y)>2.59: return "out"
        return "in"
    med=lambda a:sorted(a)[len(a)//2]
    for won in (True,False):
        Q=[p for p in P if p["won"]==won]
        if not Q: continue
        c=Counter(cls(p) for p in Q); h=Counter(p["hits"] for p in Q); fl=sum(p["fell"] for p in Q)
        print(" won " if won else " lost", len(Q), "ret", dict(c), "hits", dict(sorted(h.items())), "fell", fl,
              "| inc x %.2f |y| %.2f v %.1f | ret v %.1f" % (med([p["inc"][0] for p in Q]), med([abs(p["inc"][1]) for p in Q]), med([p["inc_v"] for p in Q]), med([p["ret_v"] for p in Q])))
        if not won:
            for k in ("out","in","own-half"):
                R=[p for p in Q if cls(p)==k]
                if R: print("   %s:"%k, [(p["inc"],p["ret"],p["hits"],int(p["fell"])) for p in R[:8]])
