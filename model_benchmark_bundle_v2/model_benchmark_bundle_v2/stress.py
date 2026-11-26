#!/usr/bin/env python3
import argparse, concurrent.futures, time, json, pathlib
from openai import OpenAI
TASKS=[
("tool","Use calculator tool to compute 732*19+44.",True),
("creative","Write a 180-word original microfiction about a key that opens only memories.",False),
("help","Give a three-step plan to debug a flaky JSON API test.",False),
("rag","Use search_knowledge to answer: what caused Greyhaven bridge closure? Cite source IDs.",True)]
def main():
 p=argparse.ArgumentParser();p.add_argument("--base-url",required=True);p.add_argument("--model",default="auto");p.add_argument("--workers",type=int,default=2);p.add_argument("--cycles",type=int,default=3);p.add_argument("--output",default="stress.jsonl");a=p.parse_args()
 c=OpenAI(base_url=a.base_url,api_key="local");m=c.models.list().data[0].id if a.model=="auto" else a.model
 def one(i):
  name,prompt,_=TASKS[i%len(TASKS)];t=time.time()
  try:r=c.chat.completions.create(model=m,messages=[{"role":"user","content":prompt}],max_tokens=400,temperature=.7)
  except Exception as e:return {"i":i,"task":name,"error":str(e),"sec":time.time()-t}
  return {"i":i,"task":name,"sec":time.time()-t,"chars":len(r.choices[0].message.content or ""),"usage":r.usage.model_dump() if r.usage else None}
 jobs=[i for cycle in range(a.cycles) for i in range(len(TASKS))]
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(one,jobs))
 pathlib.Path(a.output).write_text("\n".join(json.dumps(x) for x in rows))
 print(json.dumps({"workers":a.workers,"jobs":len(rows),"errors":sum("error" in x for x in rows),"mean_seconds":sum(x["sec"] for x in rows)/len(rows)},indent=2))
if __name__=="__main__":main()
