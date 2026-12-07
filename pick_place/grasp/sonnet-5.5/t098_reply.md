HYPOTHESIS: The target gripper's integrated command runs about 3x slower. The policy's gripper timing assumes the fingers reach the carton about 6 steps after the close command and release about 5 steps after the open command; in the target they need about 14 and 16–22. It therefore lifts or carries with open fingers, tipping the carton, and lets go too late during the -x sweep.

Run 96 weakens my case for E1 as the closing fix. In seeds 0 and 18 the original policy switches to carry and lift (intended +y about 6 cm/step, z turning positive) about 6–8 steps after its close command. At that moment the target gap is still 6.6 cm, against about 4.7 at contact, and the carton starts tilting right after. E1 delays this switch by only about one step and shaves 30–40% off a few steps. At step 8 of seed 0 it does not brake at all, although E1's scaled finger speed looks like training's. So the switch runs on the policy's own clock (joint-velocity and pose cues), not on finger closure.

Seeds 10 and 21 fail differently: a7 toggles, so the slow gripper barely closes. Seed 3 tilts from the first step of closing, during descent.

All three patterns point to one cause: the policy expects the gripper to close within about 6 steps. The natural cause-level fix mirrors the release lead: issue the close command earlier, by about 8–10 steps.

This run looks for an anticipation signal for closing. I print the median a7 pre-activation and unit 215 over the 20 steps before the first close in both environments, and the toggling around the close. I also check where else unit 215 is active (carry, release, post-release), because a positive gate there would cause spurious closes or delay release.

A clean gate needs a unit that rises steadily 8–15 steps before the close and stays low elsewhere. If unit 215 fires in post-release or carry, I need another gate.

```python
def ctx_close(d,e,W=W0o):
    tc=first_close(d,e)
    if tc<22: return None
    _,_,_,_,h1,_=policy_forward(W,d['obs'][e])
    z7=h1@W['W2'][7]+W['b2'][7]
    return tc,z7,h1
for nm,d,eps in [('TRAIN',tr,range(100)),('TARGET',tg,range(20))]:
    Z=[];U=[];post=[];carry=[];rel=[]
    for e in eps:
        r=ctx_close(d,e)
        if r is None: continue
        tc,z7,h1=r; Z.append(z7[tc-20:tc+3]); U.append(h1[tc-20:tc+3,215])
        o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph); g=d['phase_first_step'][e][1]
        if t0>0:
            tf=finger_open_step(o,t0)
            if g>0 and t0-15>g+10: carry+=list(h1[g+10:t0-15,215])
            rel+=list(h1[t0-15:t0+5,215])
            if tf>0: post+=list(h1[tf+5:,215])
    Z=np.array(Z);U=np.array(U)
    print(nm,"n",len(Z))
    print("  z7 med  t-20..t+2:",np.round(np.median(Z,0),2))
    print("  z7 p90         :",np.round(np.percentile(Z,90,0),2))
    print("  u215 med       :",np.round(np.median(U,0),2))
    for lab_,v in [('carry',carry),('release',rel),('post-release',post)]:
        v=np.array(v); print(f"  u215 {lab_}: n {len(v)} frac>-0.5 {np.mean(v>-0.5):.3f} frac>0 {np.mean(v>0):.3f} p99 {np.percentile(v,99):+.2f}")
```