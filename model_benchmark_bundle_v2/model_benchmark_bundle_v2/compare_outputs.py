#!/usr/bin/env python3
"""Compare identical benchmark case outputs across model result JSONL files."""
import argparse,json,pathlib,re,collections
def toks(s):return re.findall(r"\b[\w'-]+\b",s.lower())
def jac(a,b):
 A=set(toks(a));B=set(toks(b));return len(A&B)/max(1,len(A|B))
def main():
 p=argparse.ArgumentParser();p.add_argument("files",nargs="+");p.add_argument("--out",default="cross_model_report.md");a=p.parse_args()
 models={}
 for f in a.files:
  rows=[json.loads(x) for x in pathlib.Path(f).read_text().splitlines() if x.strip()]
  name=pathlib.Path(f).parent.name
  models[name]=collections.defaultdict(list)
  for r in rows:
   if r.get("text"):models[name][r["case_id"]].append(r)
 case_ids=sorted(set().union(*(set(m.keys()) for m in models.values())))
 lines=["# Cross-model benchmark comparison","","> Results use identical prompt IDs. Text similarity is lexical only; low overlap does not necessarily mean higher quality or originality.","","## Diversity proxy summary",""]
 for name, cases in models.items():
  cw=[r for case,rows in cases.items() if case.startswith("creative_") or case=="diversity_same_prompt" for r in rows]
  words=[len(toks(r["text"])) for r in cw]
  ttrs=[len(set(toks(r["text"])))/max(1,len(toks(r["text"]))) for r in cw]
  lines.append(f"- **{name}**: creative samples={len(cw)}, mean words={sum(words)/max(1,len(words)):.1f}, mean type-token ratio={sum(ttrs)/max(1,len(ttrs)):.3f}")
 lines += ["","## Same-prompt output comparisons",""]
 for case in case_ids:
  lines += [f"### `{case}`",""]
  per_model={}
  for name,cases in models.items():
   rows=cases.get(case,[])
   if rows:
    per_model[name]=rows
    lines.append(f"#### {name} ({len(rows)} output(s))")
    for row in rows:
     lines.append(f"**Variant {row.get('variant',1)}**")
     lines.append(row["text"].replace("\n","\n\n"))
     lines.append("")
  if len(per_model)>1:
   pairs=[]
   for n1,n2 in __import__('itertools').combinations(per_model,2):
    atext=" ".join(r["text"] for r in per_model[n1]);btext=" ".join(r["text"] for r in per_model[n2])
    pairs.append(f"{n1} vs {n2}: Jaccard={jac(atext,btext):.3f}")
   lines += ["**Cross-model lexical overlap (lower = more lexically different, not automatically better):** "+ "; ".join(pairs),""] 
 pathlib.Path(a.out).write_text("\n".join(lines),encoding="utf-8")
 print("Wrote",a.out)
if __name__=="__main__":main()
