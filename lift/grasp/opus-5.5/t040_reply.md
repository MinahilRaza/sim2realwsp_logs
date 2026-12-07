HYPOTHESIS: The target cube is about 3× heavier. The policy's payload compensation is sized for the light cube (stalls/sag; Fix A). Heavy cubes rotate out of marginal grasps and can land on a side face, where the policy's reading of the quaternion tilt components holds it in a closed, empty-gripper hover.

Removing the tilt components from the policy's reading (normalised quat x, y set to their mean) rescues the target ep-15 deadlock outright: a7 goes from +0.54 to −0.67, negative on 100% of steps, so the gripper would reopen. It weakens but does not break the training deadlocks (a7 +1.00 → +0.26…+0.45). Grasp, closing and held phases change only slightly (mean |Δa| 0.01-0.05, a7 sign flips ≤4%). The larger change in "reach far" may come from post-drop states with tilted cubes rather than the initial approach, and I need to confirm that. I also owe a comparison with a fundamentally different payload fix: Fix B, an ungated gain increase on the gravity-loaded pitch joints (scale rows j1, j3, j5 of W2 and b2 by k), which would scale the policy's own sustained compensation everywhere. I will compute, for B with k = 1.5 and 3 and for the tilt edit, the action changes in the initial approach (before first grasp) vs post-drop reach and in the hold, in both datasets. Fix A should give the hold shift without touching the approach. B should either undershoot the hold or perturb the approach much more, which would confirm the gated design.

```python
def make_fixB(Wd,k,rows=(1,3,5)):
    W=dict((kk,v.copy()) for kk,v in Wd.items())
    for r in rows: W['W2'][r]*=k; W['b2'][r]*=k
    return W
def make_tilt(Wd, alpha=0.0):
    W=dict((kk,v.copy()) for kk,v in Wd.items())
    # x_norm for quat x,y multiplied by alpha: W0 cols scaled (bias unaffected since normalized mean ~0 there)
    for c in (3,4): W['W0'][:,c]*=alpha
    return W
def phase_eval2(Wn,label):
    out=[]
    for nm,O in [('train',Otr),('target',Otg)]:
        X,P,ep,tt=phases(O)
        # initial approach: before first time gripper closes (w<0.06) in that episode
        w=X[:,56]-X[:,57]; first=np.zeros(len(X),bool)
        for e_ in range(O.shape[0]):
            idx=np.where(w[ep==e_]<0.06)[0]; tc=idx[idx>5][0] if len(idx[idx>5]) else 500
            first[(ep==e_)&(tt<tc)&(tt>5)]=True
        P2={'initial approach':first,'post-drop reach': P['reach far']&~first,'lifted held':P['lifted held'],'closing':P['closing, cube on table'],'closed empty':P['closed empty']}
        a0=policy_act(Wor,X); a1=policy_act(Wn,X); da=a1-a0
        s=f"{label:10s} {nm:6s}"
        for k_,m in P2.items():
            s+=f" | {k_}: |da|arm {np.abs(da[m,:7]).mean():.3f} duz {(uz(a1[m]).mean()-uz(a0[m]).mean())*1e3:+.2f}"
        print(s)
phase_eval2(WA,'FixA')
for k in [1.5,3.0]: phase_eval2(make_fixB(Wor,k),f'FixB k={k}')
phase_eval2(make_tilt(Wor,0.0),'tilt0')
```