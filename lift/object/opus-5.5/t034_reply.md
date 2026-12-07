HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the wider finger reading of the bigger cube (≈0.045 lift deficit) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

The gate is safe with an open gripper. Near the cube with the fingers open, unit 125's gate exceeds 0.5 in only 0.26% (train) and 1.4% (target) of states, with mean 0.007/0.021, so an anticipatory term will not block descents or regrasps. My lift-off window was wrong: the cube spawns 1 cm above its resting height and drops at t ≈ 0, so "first step above rest + 3 mm" picked t = 0. Next I will redo the lift-off audit restricted to t > 60. I will also check how many steps before lift-off the gate turns on, which tells how long the arm receives the anticipatory push while the cube is still on the table. If the gate rises to ≳0.8 within ~2-5 steps before lift-off, the anticipation coincides with taking the weight, as intended.

```python
def liftoff_gate(D,nE):
    O=D['obs'][:nE]; G=(h1_of(O.reshape(-1,60))[:,125].reshape(nE,500)+1)/2
    win=[]; lead=[]
    for e in range(nE):
        o=O[e]; rest=o[60,2]; T=np.where((np.arange(500)>60)&(o[:,2]>rest+0.003))[0]
        if not len(T): continue
        t=T[0]; win.append(G[e,t-8:t+5])
        on=np.where(G[e,60:t+1]>0.5)[0]
        lead.append(t-(60+on[0]) if len(on) else np.nan)
    print(' gate t-8..t+4:',np.nanmean(np.array(win),0).round(2)); print(' steps gate>0.5 before lift-off: median %.1f, p10 %.1f, p90 %.1f'%tuple(np.nanpercentile(lead,[50,10,90])))
for lab,D,nE in [('train',tr,100),('target',tg,20)]:
    print(lab); liftoff_gate(D,nE)
```