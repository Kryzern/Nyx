"""python show.py RUNS.jsonl [HOW MANY] [ok]"""
import json,collections,sys
R=[json.loads(l) for l in open(sys.argv[1],encoding='utf8')]; n=int(sys.argv[2]) if len(sys.argv)>2 else 6
print(sum(r['ok'] for r in R),'of',len(R),collections.Counter(r['why'][:40] for r in R).most_common(8)); s=sorted(len(r['steps']) for r in R if r['ok'])
if s: print('steps when passed: median',s[len(s)//2],'most',s[-1])
for r in [r for r in R if r['ok']==(len(sys.argv)>3)][:n]:
    print('---',r['app'],r['task'],repr(r['noise']),ascii(r.get('goal',''))[:260],'|',r['why'],'|',ascii(str(r.get('answer')))[:200],r.get('errors') or '')
    for s in r['steps'][-9:]: print('    ',ascii(s['wrote'])[:170],'=>',ascii(s.get('result',''))[:190])
