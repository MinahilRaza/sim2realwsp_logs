HYPOTHESIS: a self-reinforcing loop drives the target failures: the lagging, spring-loaded lever leaves the hand slightly ahead/forward of the lever tip, which tips the policy's gripper sign process toward closing; the slowly closing fingers are read by the policy as "leave push mode" (a[3] falls ~0.5 per cm of finger-2 closure), so it backs off at ~1.0 rad (a[1], a[3] go negative) and the handle springs back.

In ep3 the actual loss happens by the policy's own decision: at hq≈1.05-1.08 with the hand still at the lever, a[1] goes 0.64 → −0.34 and a[3] → −0.4 while the fingers have closed to 0.009-0.002, and only then does the hand drift forward. Since ep19 turned the lever to 1.57 with fingers at 0.014, pushing with partly closed fingers is mechanically feasible, so breaking the loop at the finger-reading pathway is a candidate fix: scale the W0 columns for the finger positions (obs 60, 61) with a bias compensation that keeps the network unchanged at the open-finger reference state. I will measure, for scalings 0.5/0.25/0, the actions in the training approach, turn and pull phases and in the target turn, plus p(a7>0), to see whether the target push is restored without disturbing the training phases.

```python
ref60=0.035; ref61=-0.030
def finger_scaled(s, cols=(60,61), refs=(ref60,ref61)):
    Wd=dict(W); W0n=W['W0'].copy(); b0n=W['b0'].copy()
    for c,r in zip(cols,refs):
        xr=(r-mu[c])/sd[c]; b0n += (1-s)*W0n[:,c]*xr; W0n[:,c]*=s
    Wd['W0']=W0n; Wd['b0']=b0n; return Wd
phases={'tr_appr':o_tr[appr_tr][::3],'tr_turn':Xt,'tg_turn':Xg,'tr_pull':o_tr[pull_tr][::3],'tg_fail_turn':sets['tg_fail_turn']}
def report(Wd,label):
    print(label)
    for nm,X in phases.items():
        a=policy_act(Wd,X); a0=policy_act(W,X); print(f"  {nm:12s} mean a {a.mean(0).round(2)}  p(a7>0) {(a[:,7]>0).mean():.3f}  mean|da| {np.abs(a-a0).mean():.3f}")
report(W,'ORIGINAL')
for s in [0.5,0.25,0.0]:
    report(finger_scaled(s),f'finger columns scaled by {s} (ref open)')
```