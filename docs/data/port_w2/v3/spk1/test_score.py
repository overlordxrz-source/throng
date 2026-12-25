"""Scorer test on fakes (no real speaker table): random tables stand in for L / D. Good set must print a verdict; each broken set must be refused."""
import json,numpy as np,subprocess,sys
R=json.load(open('base_a.json'))['rows']; g=json.load(open('g_s13.json'))['rows']; rd=[r for r in R if r['table'].startswith('rand')]
def fix(r,name,mode):
    r=json.loads(json.dumps(r)); r['table']=name; r['mode']=mode; al=sum(r['by_world']['alive']); tot=round(al/r['life'])-128; e=[tot//32]*32
    for i in range(tot-sum(e)): e[i]+=1
    r['by_world']['early']=e; return r
un=[r for r in g if r['table']=='unif'][0]; pm=[r for r in g if r['table']=='perm:0'][0]
rows=[fix(un,'unif',0),fix(pm,'perm:0',0),fix(un,'unif',3)]
for n,s in (('L1',pm),('D1',un),('L2',rd[0]),('L3',pm)): rows+=[fix(s,f'/x/{n}.npz',0),fix(un,f'/x/{n}.npz',3)]
def write(u=600,nd=.7,mode=4,first='L2'):
    json.dump(dict(rows=rows),open('score_main.json','w')); json.dump(dict(rows=[dict(table=f'top:/x/{n}.npz',nd=.5) for n in ('L1','D1','L2','L3')]),open('score_top.json','w'))
    json.dump({n:dict(seed={'D1':1}.get(n,int(n[1])),mode=mode if n=='D1' else 0,trainer='088ecb9e') for n in ('L1','D1','L2','L3')},open('provenance.json','w'))
    for n in ('L1','D1','L2','L3'):
        U=u if n==first else 600; np.savez(n+'.npz',u=U,hist=np.array([dict(u=i,nd=nd,n=10) for i in range(U)],dtype=object))
def go(l): r=subprocess.run([sys.executable,'score.py'],capture_output=True,text=True); print('##',l,'| exit',r.returncode,'|',(r.stdout.strip().splitlines() or [''])[-1] if r.returncode==0 else r.stderr.strip().splitlines()[-1])
write(); go('good'); print(subprocess.run([sys.executable,'score.py'],capture_output=True,text=True).stdout)
write(u=385); go('cut at 385'); write(u=400); go('400 but nd .7'); write(u=400,nd=.1); go('legit futility'); write(mode=0); go('D1 wrong mode'); write(u=400,nd=.1,first='D1'); go('D1 cut at 400')
