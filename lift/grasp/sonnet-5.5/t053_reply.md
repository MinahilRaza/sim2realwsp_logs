HYPOTHESIS: failures in both environments come from closing the gripper while the eef is still too high (bad grasps start at gz ≈ −1.9 to −2.5 cm, clean ones at about −0.4 cm). The target's contact physics turns more of these marginal closes into failures.

The last run crashed because `tr['obs']` is an NpzFile lazy lookup that re-reads the 12 MB array on every access inside my loop, and the allocation failed. It was not an analysis problem. I'll cache the arrays once, free memory, write my notes to disk (the notes file is still empty), and rerun the same analysis.

```python
import gc
gc.collect()
TR_O = np.array(tr['obs']); TG_O = np.array(tg['obs']); TR_A = np.array(tr['actions']); TG_A = np.array(tg['actions'])
TR_S = np.array(tr['success']); TG_S = np.array(tg['success'])
notes = """# NOTES (written after run 52)
## Findings
- Target vs train: matched episodes (same initial state) are identical to ~1e-4 sigma until first contact (steps ~80-100),
  then diverge abruptly (joint_acc jump ~1 sigma at the contact step). => target differs only in contact physics
  (cube/finger friction, mass or stiffness), not in arm dynamics, observations or action mapping.
- Success: train 91/100 (matched 19/20), target 17/20. Return: train 395 (matched 402), target 356.
- 'Clean grasp' (first lift within 25 steps of close onset): train 96/100, target 16/20. Bad grasps in both envs start with the
  eef too high at close onset: gz(cube-eef z) = -1.9cm (target bad) / -2.55cm (train bad, n=4) vs -0.4cm for clean ones.
  gy ~ +1cm lateral offset also correlates with bad grasps.
- Policy is very sensitive to joint_acc and joint_vel (zeroing joint_acc: mean|da7|=0.27, arm 0.21).
- Hold phase: a7 mean 0.56, std 0.55 (jittery) in train; gripper squeeze force ~ proportional to a7.
- Failures in target: ep6 (high grasp, stuck gz=-1.1cm, never lifts), ep15 (fingers close fully w/o cube, a7 stays 0.5 -> never reopens),
  ep16 (tilted-cube pinch), eps 0/8 (drops), 18 (late regrasp).
## Edits: none yet
"""
open('/work/notes.md','w').write(notes)
win=[]
for _,r in ci_tr.iterrows():
    t=int(r.t_close)
    for k in range(-12,3):
        if 0<=t+k<500: win.append(TR_O[int(r.ep),t+k])
win=np.array(win); xw=normalize(win); print('window n', len(win))
a0,h0w,h1w = act_x(xw)
sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
print('sd of gz (m)', sd[9], 'gx', sd[7], 'gy', sd[8])
for dz in [-0.01,-0.005,0.005,0.01]:
    x2 = xw.copy(); x2[:,9] += dz/sd[9]
    a2,_,_ = act_x(x2)
    print('dgz=%+.3f m  mean da7=%+.3f  mean|da arm|=%.3f  signed da arm='%(dz,(a2-a0)[:,7].mean(),np.abs(a2-a0)[:,:7].mean()), (a2-a0)[:,:7].mean(0).round(3))
gzcm = win[:,9]*100; bins=[-6,-3,-2,-1.5,-1,-0.5,0,0.5,1,3]
b=np.digitize(gzcm,bins)
print('a7 by gz bin (window):', [(bins[i-1], round(float(a0[b==i,7].mean()),2), int((b==i).sum())) for i in range(1,len(bins)) if (b==i).sum()>5])
sens=[]
for i in range(60):
    x2=xw.copy(); x2[:,i]+=1.0; a2,_,_=act_x(x2); sens.append(np.abs(a2-a0)[:,7].mean())
sens=np.array(sens); top=np.argsort(-sens)[:12]
def nm(i):
    for k,v in OBS_FIELDS.items():
        if v.start<=i<v.stop: return f"{k}[{i-v.start}]"
print('top a7-sensitive inputs (per +1sigma):', [(nm(i), round(float(sens[i]),3)) for i in top])
w7 = np.abs(W['W2'][7]); wa = np.linalg.norm(W['W2'][:7],axis=0)
print('frac of a7 weight mass in top 20 h1 units', (np.sort(w7)[::-1][:20].sum()/w7.sum()).round(3), ' median ratio a7/arm weight', np.median(w7/wa).round(3))
```