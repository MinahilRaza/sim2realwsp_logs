HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle near 1.4 Hz), and the cure is a lower arm loop gain. How the gripper command turns into a lost cube is not established yet.

The model passes its frequency check on the target: it predicts 1.37 Hz on the target's own states (1.6 hold, 2.0 approach), and the measured peak is 1.33 to 1.4 Hz. Training is looser, a predicted median of 7.5 Hz with an IQR of 0.35 to 10, against a measured 10 Hz. Side effects of a lower gain look small: hold height shifts by -0.8 to -2.2 mm against a mean z of 0.863 (margin 23 mm, so my "12 mm" was one episode), and action direction under slowed states keeps cosine 0.98 or better.

Correction to run 7: I wrote that intermediate a7 values "move it almost not at all, so a7 acts like a saturating integrator". The output does not support that. The bin (0.9, 1.01) has n = 3500 with a mean opening change of only -0.0005, which is a closed gripper blocked by the cube; my "free" mask used only the opening and included grasped states. Seed 6 in run 13 also contradicts "the gripper opens and the cube falls": z is already 0.848 at step 135 with opening 0.041, and it opens afterwards, so the cube slipped first. A grip force that depends on a7's value would explain that, a sign integrator would explain it differently, and the two call for different gripper edits. I will test both on states with the cube away from the fingers, in both environments, and start notes.md, which I have not kept.

On method, the s values so far are five strengths I read from a table. The spectral radius is a surrogate, and I will choose s by a stated margin and not by picking a minimum.

```python
def grip_data(d,eps,kk):
    G=[];
    for e in eps:
        o=d['obs'][e];a=d['actions'][e][:,7]; T=len(o)
        gap=o[:,56]-o[:,57]; gv=o[:,58]-o[:,59]; far=np.linalg.norm(o[:,7:10],axis=1)>0.06
        aa=np.concatenate([np.zeros(kk),a[:T-kk]])  # applied action (delay kk, zero fill)
        G.append((gap,gv,aa,far))
    return G
def test_models(nm,d,eps,kk):
    G=grip_data(d,eps,kk); Y=[];P1=[];S1=[];base=[];CI={sp:[] for sp in (0.01,0.05,0.1,0.2,0.5)}
    for gap,gv,aa,far in G:
        m=far[:-1]&far[1:]
        Y.append((gap[1:]-gap[:-1])[m]); base.append(np.stack([gap[:-1],gv[:-1],np.ones(len(gap)-1)],1)[m])
        P1.append(aa[:-1][m]); S1.append(np.sign(aa[:-1])[m])
        for sp in CI:
            c=0.0;cs=[]
            for x in aa: c=np.clip(c+sp*np.sign(x),-1,1); cs.append(c)
            CI[sp].append(np.array(cs)[:-1][m])
    Y=np.concatenate(Y);B=np.concatenate(base); r2=lambda X:1-((X@np.linalg.lstsq(X,Y,rcond=None)[0]-Y)**2).sum()/((Y-Y.mean())**2).sum()
    print(nm,'n',len(Y),'R2 gap+vel only',round(r2(B),4),'| + a7 (proportional)',round(r2(np.c_[B,np.concatenate(P1)]),4),'| + sign(a7)',round(r2(np.c_[B,np.concatenate(S1)]),4))
    for sp in CI: print('    + integrated sign(a7), speed',sp,round(r2(np.c_[B,np.concatenate(CI[sp])]),4))
    a=np.concatenate(P1); 
    for lo,hi in ((-1.01,-0.9),(-0.9,-0.5),(-0.5,-0.1),(-0.1,0.1),(0.1,0.5),(0.5,0.9),(0.9,1.01)):
        q=(a>=lo)&(a<hi)&(B[:,0]>0.01)&(B[:,0]<0.07); print('    free, a7 applied in',(lo,hi),'n',int(q.sum()),'mean dgap',round(float(Y[q].mean()),5) if q.sum()>5 else None)
test_models('TRAIN all 100',tr,range(100),0); test_models('TARGET',tg,range(20),3)
# order of events at each loss of a lifted cube in the target: does z fall before the gap widens?
print('losses in target: seed, step z drops below 0.84 | gap there | mean applied a7 over 10 steps before | gap 10 before | first step gap>0.05 after')
for e in range(20):
    o=tg['obs'][e]; l=tg['is_success'][e].astype(bool); gap=o[:,56]-o[:,57]; a=tg['actions'][e][:,7]
    for t in np.where(l[:-1]&~l[1:])[0]:
        if t<15 or l[max(0,t-5):t].sum()<5: continue
        w=np.where(gap[t:]>0.05)[0]; print('  seed',idx[e],'t',t,'gap',round(float(gap[t]),4),'a7 applied',round(float(a[t-13:t-3].mean()),2),'gap-10',round(float(gap[t-10]),4),'open at +',int(w[0]) if len(w) else None)
open('/work/notes.md','w').write('''# NOTES (after run 17)
- Target = 3-step action delay on all 8 channels (first motion step 4 vs 1, 20/20 episodes; lag-3 R2 best) + arm response x1.22 on all joints (first displacement ratio 1.219-1.229; looks like stiffer controller, dv/dv 0.40 vs 0.44; provisional).
- Linear closed-loop model (fitted plant + finite-difference K incl. acc): max|eig| target hold 1.19 / approach 1.17 at s=1; freq predicted 1.4-2.0 Hz, measured 1.33-1.4 Hz.
- Arm row scale s on W2[:7], b2[:7]: hold/app radius 1.15/1.12 (0.82), 1.09/1.04 (0.6), 1.02/1.00 (0.45), 0.98/1.00 (0.3). 5 strengths looked at.
- REJECTED: W0 velocity predictor T=0.1-0.2 (radius worse, 1.24-1.33); derived T=0.049, fv=0.056: about equal to plain scaling.
- CORRECTION: run 7 claim 'a7 is a saturating integrator' was confounded by grasped states; retested in run 17.
- No edit saved yet.
''')
```