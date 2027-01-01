import json,sys,time,threading,urllib.request,concurrent.futures as cf
BASE,LABEL,OUT=sys.argv[1:4]
P={
"zh_prose":["写一篇约800字的散文，题目是《冬夜的灯》，描写北方小城冬夜的街景和人情。","写一篇约800字的散文，题目是《外婆的菜园》，描写童年夏天的乡村记忆。","写一篇约800字的短篇小说，讲一位退休邮递员最后一次送信的故事。","写一篇约800字的游记，记录清晨独自登上海边灯塔的经历。"],
"en_essay":["Write a detailed 600-word explanation of how speculative decoding speeds up LLM inference.","Write a detailed 600-word explanation of why the Roman Republic turned into an empire.","Write a detailed 600-word explanation of how vaccines train the immune system.","Write a detailed 600-word essay on the trade-offs between remote and office work."],
"code":["Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, type hints and pytest tests.","Write a complete TypeScript event emitter class with typed events, once(), off(), and unit tests.","Write a Rust program that parses a CSV file and prints per-column statistics, with error handling.","Write SQL DDL for a library lending system plus five useful queries with comments."],
"math":["Solve step by step: find all real x with x^4 - 10x^3 + 35x^2 - 50x + 24 = 0, then verify with Vieta's formulas.","Step by step, compute the integral of x^2 * e^(-x) from 0 to infinity, and verify by a second method.","A bag has 5 red, 4 blue and 3 green balls. Three are drawn without replacement. Step by step, find the probability of every colour combination.","Prove by induction that the sum of the first n cubes equals (n(n+1)/2)^2, then check n = 1 to 6 in detail."],
"extract":["Convert to JSON with name, date, items[{sku,qty,unit_price}], total: 'Invoice for Acme Corp dated 2026-11-03: 12 x WID-100 at $4.50, 3 x GEAR-22 at $19.99, 40 x BOLT-7 at $0.15. Total due $119.97.' Then give a markdown table and explain the total.","Extract every person, role and deadline as JSON, then as a markdown table, then summarise: 'Mia leads design and ships mockups by 4 May. Omar owns the API, due 18 May. Lena tests from 20 May to 2 June. Raj writes docs by 5 June.'","Turn this log into JSON records, then a table, then explain the incident: '09:01 web-1 ERROR timeout db-2; 09:02 db-2 WARN connections 498/500; 09:04 web-2 ERROR timeout db-2; 09:07 db-2 INFO restarted; 09:08 web-1 INFO recovered'.","Convert this recipe into JSON with ingredients, steps and times, then a shopping table, then scale it to 10 people: 'For 4: 300 g pasta, 2 eggs, 100 g bacon, 50 g cheese. Boil pasta 9 min, fry bacon 6 min, mix off heat with eggs and cheese 1 min.'"]}
def go(kind,i,p,n=512):
    b={"model":"qwen4-35b-a3b","messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0,"stream":True,"stream_options":{"include_usage":True},"chat_template_kwargs":{"enable_thinking":False}}
    r=urllib.request.Request(BASE+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    t0=time.perf_counter();tf=None;u=tm=None;txt=""
    with urllib.request.urlopen(r,timeout=120) as f:
        for l in f:
            if not l.startswith(b"data: ") or b"[DONE]" in l: continue
            d=json.loads(l[6:]);u=d.get("usage") or u;tm=d.get("timings") or tm
            for c in d.get("choices") or []:
                s=(c.get("delta") or {}).get("content")
                if s: tf=tf or time.perf_counter();txt+=s
    te=time.perf_counter()
    return dict(label=LABEL,kind=kind,i=i,n=u["completion_tokens"],ttft=tf-t0,dec=te-tf,total=te-t0,timings=tm,text=txt)
for p in ["Say hello in five words.","Explain how tides work in 300 words.","用200字介绍长城。","Write a bash script that rotates log files."]: go("warm",0,p,300)
with cf.ThreadPoolExecutor(4) as ex: list(ex.map(lambda p:go("warm",0,p,200),["Describe a volcano.","介绍一下熊猫。","Write a Go HTTP server.","List ten facts about Mars."]))
res=[]
for i in range(4):
    for k in P: res.append(dict(mode="x1",**go(k,i,P[k][i])))
jobs=[(k,i) for i in range(4) for k in P]
walls=[]
for rep,(a,z) in enumerate([("Please answer carefully. ","请认真完成。"),("Take your time and be thorough. ","请细致地写。")]):
    t=time.perf_counter()
    with cf.ThreadPoolExecutor(4) as ex: r4=list(ex.map(lambda q:go(q[0],q[1],(z if q[0]=="zh_prose" else a)+P[q[0]][q[1]]),jobs))
    wall=time.perf_counter()-t;walls.append((round(wall,2),round(sum(r["n"] for r in r4)/wall)))
    res+=[dict(mode="x4",rep=rep,wall=wall,**r) for r in r4]
json.dump(res,open(OUT,"w",encoding="utf-8"),ensure_ascii=False)
for m in("x1","x4"):
    for k in [*P,None]:
        x=[r for r in res if r["mode"]==m and k in(None,r["kind"])]
        print(LABEL,m,k or "ALL","%.0f tok/s"%(sum(r["n"]-1 for r in x)/sum(r["dec"] for r in x)),"ttft p50 %.0f ms"%(sorted(r["ttft"] for r in x)[len(x)//2]*1000))
print(LABEL,"x4 (wall, agg)",walls,"tokens",sum(r["n"] for r in res if r["mode"]=="x4"),flush=True)
