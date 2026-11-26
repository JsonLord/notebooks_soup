#!/usr/bin/env python3
import argparse,json,pathlib,re,collections,math
def tokenize(s):return re.findall(r"\b[\w'-]+\b",s.lower())
def metrics(text):
 t=tokenize(text);ngrams=[tuple(t[i:i+3]) for i in range(max(0,len(t)-2))]
 return {"words":len(t),"type_token_ratio":round(len(set(t))/max(1,len(t)),4),"unique_trigrams":len(set(ngrams)),"trigram_ratio":round(len(set(ngrams))/max(1,len(ngrams)),4)}
def jaccard(a,b):
 A=set(tokenize(a));B=set(tokenize(b));return len(A&B)/max(1,len(A|B))
def main():
 p=argparse.ArgumentParser();p.add_argument("files",nargs="+",help="benchmark results.jsonl files");p.add_argument("--output",default="diversity_comparison.json");a=p.parse_args()
 allm={}
 for fn in a.files:
  rows=[json.loads(x) for x in pathlib.Path(fn).read_text().splitlines() if x.strip()]
  label=pathlib.Path(fn).parent.name; cw=[r for r in rows if r["category"] in ("creative_writing","creative_diversity") and r.get("text")]
  bycase=collections.defaultdict(list)
  for r in cw:bycase[r["case_id"]].append(r["text"])
  metrics_bycase={k:{"n":len(v),"mean_words":round(sum(metrics(x)["words"] for x in v)/len(v),1),"mean_ttr":round(sum(metrics(x)["type_token_ratio"] for x in v)/len(v),3),"mean_trigram_ratio":round(sum(metrics(x)["trigram_ratio"] for x in v)/len(v),3),"mean_pairwise_jaccard":round(sum(jaccard(v[i],v[j]) for i in range(len(v)) for j in range(i+1,len(v)))/max(1,(len(v)*(len(v)-1)/2)),3)} for k,v in bycase.items()}
  allm[label]=metrics_bycase
 out={"warning":"Lexical diversity is only a proxy; it cannot score originality, coherence, quality, genre range, or meaningful variation. Judge outputs manually using scorecard.","models":allm}
 pathlib.Path(a.output).write_text(json.dumps(out,indent=2))
 print(json.dumps(out,indent=2))
if __name__=="__main__":main()
