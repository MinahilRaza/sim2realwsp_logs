HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse.

Both candidates make target turning and pull actions much more training-like, as measured against matched training actions:

| Candidate | Cosine, turn | Cosine, pull |
|---|---|---|
| Original | 0.18 | 0.23 |
| Gripper gate A (unit 248) | 0.60 | 0.57 |
| Arm feedforward B | 0.59 | 0.68 |

Unit 248 switches on as soon as the handle moves (+0.60 at 0.01-0.05 rad, ≥ +0.54 throughout the turn, -0.59 before contact). It is therefore a clean early gate for "handle engaged", whereas unit 2 ramps up slowly.

Next I will check the late-stage failures that matter for success at step 500:
- Episode 0: the door is stuck at 0.16 rad with the handle sagged to 1.14.
- Episode 7: the door is pushed back from 0.28 to 0.18.
- Episode 3: re-engagement after spring-back.

For each I will compare the original policy's closed-loop pull drive with A's and B's. If A turns those stalled states into a solid positive pull drive, it covers the whole failure chain, not just the first turn; if only B does, a combination may be needed.

```python
def state_eval(e, ts, Wds):
    X=otg[e,ts]
    rows=[]
    for nm,Wd in Wds.items():
        A=cl_actions(Wd,X); rows.append((nm, (A@u_pull).round(2), (A@u).round(2)))
    print(f'ep{e} t={list(ts)} hinge {otg[e,ts,hg][:,0].round(2)} hq {otg[e,ts,hq][:,0].round(2)} width {width(otg)[e,ts].round(3)} dist {np.linalg.norm(otg[e,ts][:,S("handle_to_eef_pos")],axis=-1).round(3)}')
    for r in rows: print('    ',r[0],'pull-dir',r[1],' turn-dir',r[2])
Wds={'orig':W0,'A248':cands['A248_0.6'],'B2':cands['B2_k1.0']}
state_eval(0, np.arange(170,500,40), Wds)
state_eval(7, np.arange(170,330,20), Wds)
state_eval(3, np.arange(150,320,20), Wds)
# train reference: pull-dir in training pull/open phase
print('train pull-dir in pull phase', (atr[lab_tr=='pull'][:,:7]@u_pull).mean().round(2), ' open phase', (atr[lab_tr=='open'][:,:7]@u_pull).mean().round(2))
```