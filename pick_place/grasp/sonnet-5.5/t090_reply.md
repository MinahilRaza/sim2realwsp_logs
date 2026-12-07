HYPOTHESIS: The target gripper's integrated command runs about 3x slower. On release, cartons are let go about 13 steps late along the -x sweep, and fall outside when the open decision also lingers (seeds 4 and 17). On closing, contact comes later and the finger-speed brake on carry onset is under-read, so the arm starts carrying before the grasp is secure and tips the carton.

Run 88 sets the range for the release lead:
- c=0: target 6 of 8 land inside, training 75 of 75.
- c=1.0–1.25: target 8 of 8 inside and training 74 of 75.
- c=1.5: training z7 comes within 0.3 of opening in 9 of 72 episodes before the approach, against 3–5 at c=1.0–1.25.

The target's long dead time protects it: a short dip cannot open the gripper there. The fast training gripper is the one that punishes early opens. I'll keep c≈1–1.25 and finalize it after the closing fix, because the closing failures (8 of 10 target failures) matter more.

This run goes back to the closing fix, E1: rescaling the gripper_qvel inputs by k. I fit a data-only linear map from joint deltas to hand motion in the closing windows. I then compare the hand motion intended over the 12 steps after the close command for every target episode: original policy vs E1 at k = 2, 2.5, 3, alongside the same seed in training.

E1 is supported if, in the early-carry failures (seeds 0, 9, 10, 14, 18), the original target +y carry drive is replaced by training-like holding or -y motion, while target successes change little. It is refuted if E1 shifts motion indiscriminately or overshoots training levels.

```python
# data model: hand displacement per step vs joint displacement per step, closing windows (lstsq on DATA, not weights)
def close_cmd(d,e):
    a=d['actions'][e]; g=d['phase_first_step'][e][1]
    if g<0: g=min(200,499)
    pos=np.where(a[:g+1,7]<=0)[0]
    return int(pos[-1]+1) if len(pos) else 0
Xq=[];Ye=[]
for d,eps in [(tr,range(100)),(tg,range(20))]:
    for e in eps:
        tc=close_cmd(d,e); o=d['obs'][e]
        for t in range(max(tc-5,0),min(tc+20,499)):
            Xq.append(o[t+1,14:21]-o[t,14:21]); Ye.append(o[t+1,49:52]-o[t,49:52])
Xq=np.array(Xq);Ye=np.array(Ye); J=np.linalg.lstsq(Xq,Ye,rcond=None)[0].T
print("J fit R2:",np.round(1-((Ye-Xq@J.T)**2).sum(0)/((Ye-Ye.mean(0))**2).sum(0),3))
def intended(W,o,ts): 
    a=policy_act(W,o[ts]); return (0.05*a[:,:7]@J.T).sum(0)*100  # cm over window
WEk={k:make_E1(k) for k in [2.0,2.5,3.0]}
print("seed succ | train-orig | target orig | E1 k2 | k2.5 | k3   (cm over 12 steps after close cmd, x y z)")
for e,s in enumerate(tseeds):
    o=tg['obs'][e]; tc=close_cmd(tg,e); ts=np.arange(tc,min(tc+12,500))
    s_=int(s); otr=tr['obs'][s_]; tct=close_cmd(tr,s_); tst=np.arange(tct,min(tct+12,500))
    f=lambda v: f"({v[0]:+5.1f},{v[1]:+5.1f},{v[2]:+5.1f})"
    print(f"{s:3d} {int(tg['success'][e])} | {f(intended(W0o,otr,tst))} | {f(intended(W0o,o,ts))} | "+" | ".join(f(intended(WEk[k],o,ts)) for k in [2.0,2.5,3.0]))
```