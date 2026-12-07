HYPOTHESIS: the target gripper actuates ~3x more slowly while the memoryless policy's arm timing (carry onset after the close command, continued drift after the open command) is driven by arm/carton configuration, not finger state, so grasps are missed/toppled and releases land outside the compartment.

Amplifying the finger-state input columns does not produce any "wait" behaviour — the network has no latent finger-gated program to strengthen, it just perturbs the arm actions — so the fix must either slow the arm (so the sequence's timing matches the slower fingers) or add a gate. For the slow-arm option the obstacle is output saturation (54% of arm outputs are beyond ±1), so I now quantify, per task phase (approach, closing, lift/carry, release), how uniformly a rescaling of the arm output rows by s would slow each joint, and how large the pre-clip outputs are in the critical closing/release windows.

```python
out_tr = out  # (100,500,8) pre-clip, training
A_all = tr['actions']
ph = tr['phases']
# define phase windows per episode
def windows(e):
    g = tr['phase_first_step'][e,1]; pl = tr['phase_first_step'][e,4]
    cmd = A_all[e,:,7]
    # close command onset: first step with cmd>0.5 sustained 4 steps before grasp
    cl = None
    for t in range(500-4):
        if (cmd[t:t+4]>0.5).all(): cl=t; break
    return cl, g, pl
seg = {'approach':[], 'closing':[], 'liftcarry':[], 'release':[]}
for e in range(100):
    cl,g,pl = windows(e)
    if cl is None or g<0 or pl<0: continue
    seg['approach'].append(out_tr[e, max(0,cl-30):cl, :7])
    seg['closing'].append(out_tr[e, cl:g+5, :7])
    seg['liftcarry'].append(out_tr[e, g+5:pl-6, :7])
    seg['release'].append(out_tr[e, pl-6:pl+10, :7])
for k,v in seg.items():
    v = np.concatenate(v)
    a = np.clip(v,-1,1)
    print(f'{k:10s} n={len(v):5d} median|pre| per joint', np.median(np.abs(v),axis=0).round(2), ' frac|pre|>3', (np.abs(v)>3).mean(axis=0).round(2))
    for s in [0.33, 0.25]:
        r = np.abs(np.clip(s*v,-1,1)).mean(axis=0)/np.abs(a).mean(axis=0)
        print(f'      s={s}: speed ratio per joint', r.round(2))
```