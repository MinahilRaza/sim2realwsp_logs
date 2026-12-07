HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

The slow-mode comparison supports M1. In reach its slow modes are 0.980/0.962/0.935 (τ = 50/26/15 steps) versus 0.984/0.958/0.938 in training, and the y mode settles within about 7 steps. The lower gains therefore do not slow the convergence that the original policy relies on before the grasp. Gain-only (.3,.6) is also stable (hold 0.958), but it bends the descent path (j3 ratio) and leaves the hand-open chatter at 18.5%, so I keep it as the documented alternative. The offline check before saving: for every one of the 120 recorded episodes, the averaged loop in that episode's reach, pregrasp and hold must be below 1 at delay 2, and the saved weights must reproduce M1. I save M1 now, with a copy and notes, and report these checks.

```python
for k in ('W0','b0','W2','b2'): print(k,save_edit(k,M1[k]))
W=current_weights(); print(edited(), 'W1,b1 unchanged',all(np.array_equal(W[k],weights[k]) for k in ('W1','b1')))
import shutil; shutil.rmtree('/work/best_1',ignore_errors=True); shutil.copytree('/work/edited','/work/best_1')
chk=T[:,::7].reshape(-1,60); print('saved == M1 max diff',np.abs(raw(W,chk)-raw(M1,chk)).max())
def ep_eigs(ob,lab,S,ids=None):
    for nm,(a0,a1) in dict(reach=(20,50),pregrasp=(60,80),hold=(120,400)).items():
        eo=[];em=[]
        for e in range(ob.shape[0]):
            s=S[e,a0:a1:12]; 
            if nm=='hold':
                s=s[s[:,2]>.845]
                if len(s)<4: continue
            h=nm=='hold'
            for Wv,L in ((weights,eo),(W,em)): L.append(osc_max([k.mean(0)[:7] for k in gains(Wv,s,h)],RG,2)[0])
        eo=np.array(eo); em=np.array(em); print(lab,nm,'n episodes',len(em),'orig median %.3f max %.3f frac<1 %.2f'%(np.median(eo),eo.max(),(eo<1).mean()),'| M1 median %.3f max %.3f frac<1 %.2f'%(np.median(em),em.max(),(em<1).mean()))
ep_eigs(tr['obs'],'train episodes (target dynamics d2)',trs); ep_eigs(T,'target episodes',tas)
a0=tr['actions'].astype(float); r=np.clip(raw(W,tr['obs'].reshape(-1,60)),-1,1).reshape(100,500,8)
for nm,(x,y) in dict(early=(0,20),reach=(20,60),pre=(60,85),grasp=(85,105),hold=(105,500)).items(): print('train action change',nm,'rms',np.sqrt(((r-a0)[:,x:y]**2).mean((0,1))),'| mean',(r-a0)[:,x:y].mean((0,1)))
open('/work/notes.md','w').write('''# findings
- target: 2-step action delay (lag2 R2~1) + joint gain 1.2x (kp~62.5): v+ = .39v+.103a ; train .446,.0876. gripper speed, cube mass, friction: no change found.
- failure: high-gain policy loop unstable at delay 2 (|l| reach 1.12, pregrasp 1.23, hold 1.36; T~7-10); train chatter is period 2.
- EDIT (best_1): W0/b0 = lead (q+0.0453v via geometry), velocity input of joints 0,2,4,5,6 x0.154, their acc input 0; W2/b2 rows wob 0.4, j1/j3 0.85. a7 row untouched.
- all phases <1 at delay 2, d3 hold ~0.99; slow modes match training; a7<0 on target hold 18.5% -> 10.8%. alternative gain-only (.3,.6) also stable.
''');
```