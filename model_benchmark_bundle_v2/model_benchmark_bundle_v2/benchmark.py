#!/usr/bin/env python3
import argparse, json, os, time, statistics, pathlib, traceback, hashlib
from openai import OpenAI

KB={
"bridge":[
{"id":"DOC-GH-14","title":"Greyhaven Bridge Closure Notice","text":"The Greyhaven bridge closed after flood damage weakened two support piers, debris blocked the eastern channel, and inspectors found cracks in the deck. Reopening requires structural repairs, debris removal, and a load test signed by the county engineer."},
{"id":"DOC-GH-22","title":"Greyhaven Inspection Update","text":"The bridge remains closed. The eastern channel debris has been removed, but pier reinforcement and the final load test are outstanding."},
{"id":"DOC-GH-31","title":"Greyhaven Public Notice","text":"Residents should use the northern ferry until the engineer signs the load test. The notice does not provide a reopening date."}],
"policy":[
{"id":"POL-RET-2024","title":"Retention Policy v1","text":"Version 1 retains support logs for 180 days. Deletion requests are processed within 30 days."},
{"id":"POL-RET-2025","title":"Retention Policy v2","text":"Version 2 retains support logs for 90 days. Deletion requests are processed within 14 days. Backups expire within 60 days."}],
"tasks":[
{"id":"T-17","title":"Deploy dashboard","text":"Status: blocked. Dependency: T-12. Owner: Alex. Do not deploy until dependency is complete."},
{"id":"T-12","title":"Validate data pipeline","text":"Status: in progress. Owner: Sam. Last check found two schema mismatches. Next step: reconcile schemas and rerun validation."}]
}
TOOLS=[
{"type":"function","function":{"name":"calculator","description":"Calculate arithmetic. Use this tool for arithmetic.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}},
{"type":"function","function":{"name":"search_policy","description":"Search fictional policy records.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}},
{"type":"function","function":{"name":"open_policy","description":"Open policy by document ID.","parameters":{"type":"object","properties":{"document_id":{"type":"string"}},"required":["document_id"]}}},
{"type":"function","function":{"name":"get_task","description":"Fetch a task record by ID.","parameters":{"type":"object","properties":{"task_id":{"type":"string"}},"required":["task_id"]}}},
{"type":"function","function":{"name":"search_knowledge","description":"Search synthetic knowledge base and return snippets with source IDs.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]
def tool_run(name,args):
    if name=="calculator":
        import ast,operator,math
        expr=args.get("expression","")
        try:
            tree=ast.parse(expr,mode="eval")
            def ev(n):
                if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)): return n.value
                if isinstance(n,ast.BinOp) and type(n.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.Mod):
                    return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow,ast.Mod:operator.mod}[type(n.op)](ev(n.left),ev(n.right))
                if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.UAdd,ast.USub): return ev(n.operand) if isinstance(n.op,ast.UAdd) else -ev(n.operand)
                if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="sqrt" and len(n.args)==1: return math.sqrt(ev(n.args[0]))
                raise ValueError("Unsupported expression")
            return {"result":ev(tree.body)}
        except Exception as e:return {"error":str(e)}
    if name=="search_policy":
        q=args.get("query","").lower()
        hits=[d for d in KB["policy"] if any(k in (d["title"]+" "+d["text"]).lower() for k in q.split())]
        return {"results":hits}
    if name=="open_policy":
        return next((d for d in KB["policy"] if d["id"]==args.get("document_id")),{"error":"document not found"})
    if name=="get_task":
        return next((d for d in KB["tasks"] if d["id"]==args.get("task_id")),{"error":"task not found"})
    if name=="search_knowledge":
        q=args.get("query","").lower()
        rank=lambda d:sum(k in (d["title"]+" "+d["text"]).lower() for k in q.split())
        return {"snippets":sorted(KB["bridge"],key=rank,reverse=True)[:3]}
    return {"error":"unknown tool"}

def call_tool_cycle(client,model,prompt,max_tokens,seed=None):
    msgs=[{"role":"user","content":prompt}]
    t0=time.time(); traces=[]; tool_call_total=0
    # Maximum 3 cycles prevents infinite loops and lets multi-step requests continue
    for cycle in range(3):
        resp=client.chat.completions.create(model=model,messages=msgs,tools=TOOLS,tool_choice="auto",temperature=0.15,max_tokens=max_tokens,seed=seed)
        msg=resp.choices[0].message
        calls=msg.tool_calls or []
        if not calls:
            return {"text":msg.content or "", "trace":traces,"tool_calls":tool_call_total,
                   "seconds":time.time()-t0,"usage":resp.usage.model_dump() if resp.usage else None}
        tool_call_total+=len(calls)
        msgs.append({"role":"assistant","content":msg.content or "", "tool_calls":[c.model_dump() for c in calls]})
        for c in calls:
            try:args=json.loads(c.function.arguments or "{}")
            except Exception:args={}
            result=tool_run(c.function.name,args); traces.append({"tool":c.function.name,"args":args,"result":result})
            msgs.append({"role":"tool","tool_call_id":c.id,"content":json.dumps(result,ensure_ascii=False)})
    final=client.chat.completions.create(model=model,messages=msgs,temperature=0.15,max_tokens=max_tokens,seed=seed)
    return {"text":final.choices[0].message.content or "", "trace":traces,"tool_calls":tool_call_total,
            "seconds":time.time()-t0,"usage":final.usage.model_dump() if final.usage else None}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base-url",required=True);ap.add_argument("--model",default="auto")
    ap.add_argument("--rounds",type=int,default=1);ap.add_argument("--max-tokens",type=int,default=1200)
    ap.add_argument("--creative-variants",type=int,default=2);ap.add_argument("--output",default="benchmark-results")
    ap.add_argument("--only",default="");ap.add_argument("--temperature-creative",type=float,default=0.85)
    ap.add_argument("--temperature-diversity",type=float,default=0.95);ap.add_argument("--seed-base",type=int,default=1234)
    args=ap.parse_args()
    client=OpenAI(base_url=args.base_url,api_key="local")
    model=client.models.list().data[0].id if args.model=="auto" else args.model
    prompts=json.load(open(pathlib.Path(__file__).with_name("prompts.json")))
    if args.only:
        allowed=set(args.only.split(","));prompts=[p for p in prompts if p["category"] in allowed]
    out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for roundno in range(args.rounds):
      for p in prompts:
        variants=p.get("variants",1) if p.get("category") in ("creative_writing","creative_diversity") else 1
        if p.get("category")=="creative_diversity": variants=max(variants,args.creative_variants)
        for variant in range(variants):
          started=time.time()
          try:
            if p.get("tools"):
              res=call_tool_cycle(client,model,p["prompt"],args.max_tokens)
            else:
              temp=args.temperature_diversity if p["category"]=="creative_diversity" else (args.temperature_creative if p["category"]=="creative_writing" else 0.2)
              res=client.chat.completions.create(model=model,messages=[{"role":"user","content":p["prompt"]}],
                    temperature=temp,max_tokens=args.max_tokens,seed=seed)
              res={"text":res.choices[0].message.content or "", "seconds":time.time()-started,
                   "usage":res.usage.model_dump() if res.usage else None,"tool_calls":0,"trace":[]}
            row={"round":roundno+1,"variant":variant+1,"case_id":p["id"],"category":p["category"],"model":model,"prompt":p["prompt"],**res}
          except Exception as e:
            row={"round":roundno+1,"variant":variant+1,"case_id":p["id"],"category":p["category"],"model":model,"error":str(e),"traceback":traceback.format_exc()}
          rows.append(row)
          print(f"{row['category']}/{row['case_id']} v{row['variant']} | {row.get('seconds',0):.1f}s | tools={row.get('tool_calls',0)}")
          if row.get("text"): print(row["text"][:280].replace("\n"," ")+"...\n")
    with open(out/"results.jsonl","w",encoding="utf-8") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    cats={}
    for category in sorted(set(r["category"] for r in rows)):
        subset=[r for r in rows if r["category"]==category]
        times=[r["seconds"] for r in subset if "seconds" in r]
        cats[category]={"runs":len(subset),"mean_seconds":round(statistics.mean(times),2) if times else None,
            "tool_calls":sum(r.get("tool_calls",0) for r in subset),"errors":sum("error" in r for r in subset)}
    json.dump({"model":model,"category_summary":cats,"run_count":len(rows)},open(out/"summary.json","w"),indent=2)
    print("\nSUMMARY\n"+json.dumps(cats,indent=2))
if __name__=="__main__":main()
