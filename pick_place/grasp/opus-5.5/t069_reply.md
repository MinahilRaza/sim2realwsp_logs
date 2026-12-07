HYPOTHESIS: The target gripper's ramp is about 3x slower. In the original policy the slow closing reads as nearly stopped, weakening the descend-while-closing drive, so the arm's lift latch fires before the fingers reach the carton. Fix A, the finger-velocity recalibration, corrects that misreading.

Run 67's comparison favours A over the output-side alternative C. A (k=3.05) holds at 5 of 10 premature-lift initiation states against 1 of 10 originally, and k=2 or 4 give 5-6 of 10, so the result does not depend on the exact factor. Shifting the a7 bias by ±0.5 (C) leaves the arm unchanged but flips the gripper sign in 7-33% of carry states, so it would disrupt holding and release. C is rejected.

A has small side effects in states with nearly static fingers (|Δa_arm| about 0.04-0.05). It also flips the a7 sign in 1.3% (target) and 3.5% (training) of carry states. Those flips could move the release timing, which matters in the target because of the 20-step opening dead time. I will check them by comparing release-onset steps under A and the original along the recorded carry trajectories of both environments. I will also check whether A's flips are early-open or late-open, and whether any occur mid-carry, which would risk dropping the carton. If A's flips are confined to the steps around release, or move it earlier by at most a step, A is safe on this axis. If A delays release or opens mid-carry, that pathway needs a correction.

```python
def release_onset_under(W, O, P, e):
    o=O[e]; ph=P[e]
    c=np.where(ph[:,3])[0]
    if len(c)==0: return None
    t0=c[0]
    a7=acts(W,o[t0:min(t0+80,500)])[:,7]
    r=np.where(a7<0)[0]
    return (t0, t0+int(r[0]) if len(r) else None)
rows=[]
for nm,O,P,E in [('tg',TGO,TGP,range(20)),('tr',TRO,TRP,range(100))]:
    for e in E:
        r0=release_onset_under(Wo,O,P,e); rA=release_onset_under(Wc,O,P,e)
        if r0 is None: continue
        rows.append((nm,e,r0[0],r0[1],rA[1]))
dfrel=pd.DataFrame(rows,columns=['env','e','carry_on','rel_orig','rel_A'])
dfrel['shift']=dfrel.rel_A-dfrel.rel_orig
print(dfrel.groupby('env')['shift'].describe())
print(dfrel[dfrel['shift']!=0].to_string())
# where do carry-phase a7 sign flips under A occur relative to release onset (orig)?
fl=[]
for nm,O,P,E in [('tg',TGO,TGP,range(20)),('tr',TRO,TRP,range(100))]:
    for e in E:
        lab=phase_lab(P[e:e+1])[0]; m=np.where(lab==2)[0]
        if len(m)==0: continue
        a0=acts(Wo,O[e,m])[:,7]; aA=acts(Wc,O[e,m])[:,7]
        f=np.where(np.sign(a0)!=np.sign(aA))[0]
        r0=release_onset_under(Wo,O,P,e)
        for i in f: fl.append((nm,e,int(m[i]),int(m[i]-(r0[1] if r0 and r0[1] else 0)),round(float(a0[i]),2),round(float(aA[i]),2)))
dff=pd.DataFrame(fl,columns=['env','e','t','t_minus_release','a7_orig','a7_A'])
print('carry flips:',len(dff)); print(dff.groupby('env').t_minus_release.describe())
print('flip direction counts (orig>0 -> A<0 = earlier open):', dff.groupby('env').apply(lambda d: (int(((d.a7_orig>0)&(d.a7_A<0)).sum()), int(((d.a7_orig<0)&(d.a7_A>0)).sum()))).to_dict())
```