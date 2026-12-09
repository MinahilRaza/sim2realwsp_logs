HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

Edit A is saved: only W0 changed, exactly the 6×6 arm-qd and 6×3 tip-velocity columns at ×0.5 and the 6 f1x-qd columns at 0. A copy is in /work/best_1. Now I will run the offline checks I committed to, on the saved weights:
1. Calm states: action change at training near-goal states with fingertip speed < 0.05 m/s, in rad of joint target and as commanded-fingertip displacement.
2. Phase map: mean action change per phase (far / near-moving / near-calm) across all 100 training and 20 target rollouts, including the body outputs.
3. Reactivity: at the robot's oscillating hold states, how far the edited action lies from the policy's "static intent" (the same state with all velocity inputs zeroed), compared with the original. It should roughly halve.

If calm-state changes stay at the few-millimetre level and the reactivity halves, the edit does what the diagnosis requires without moving the hold point.

```python
Wc = current_weights()
def phase_changes(D, es):
    out={'far':[], 'near_moving':[], 'near_calm':[]}; tipd={'far':[], 'near_moving':[], 'near_calm':[]}; body=[]
    for e in es:
        L=int(D['length'][e]); o=D['obs'][e,:L]; d,v=dist_speed(D,e)
        a0=np.clip(policy_forward(W_orig,o)[-1],-3,3); a1=np.clip(policy_forward(Wc,o)[-1],-3,3)
        dth=np.abs((np.clip(a1[:,:6],-1,1)-np.clip(a0[:,:6],-1,1))*half).max(1)
        body.append(np.abs(a1[:,6:]-a0[:,6:]).mean(0))
        ph=np.where(d>=0.06,'far',np.where(v>0.05,'near_moving','near_calm'))
        sel=np.where(ph=='near_calm')[0][::3]
        for p in out: out[p]+=list(dth[ph==p])
        if len(sel):
            p0=commanded_tip(W_orig,o[sel]); p1=commanded_tip(Wc,o[sel]); tipd['near_calm']+=list(np.linalg.norm(p1-p0,axis=1))
    print('  max-joint |dtheta| (rad) mean/p90 by phase:', {p:(round(np.mean(v),4), round(np.percentile(v,90),4), len(v)) for p,v in out.items() if len(v)})
    if tipd['near_calm']: print('  near_calm commanded-tip shift (cm) mean/p90/max', np.round(np.array([np.mean(tipd['near_calm']),np.percentile(tipd['near_calm'],90),np.max(tipd['near_calm'])])*100,2))
    print('  body output |da| mean', np.round(np.mean(body,0),3))
print('TRAIN'); phase_changes(tr, range(100))
print('TARGET'); phase_changes(tg, range(20))
VEL_ALL=np.r_[ARMQD6,F1X_QD,TV_COLS]
def reactivity(D, es):
    r0=[]; r1=[]
    for e in es:
        L=int(D['length'][e]); d,v=dist_speed(D,e)
        if not (d<0.05).any(): continue
        n0=int(np.argmax(d<0.05))+10; o=D['obs'][e,n0:L]; oz=o.copy(); oz[:,VEL_ALL]=0
        az=np.clip(policy_forward(W_orig,oz)[-1][:,:6],-1,1)
        a0=np.clip(policy_forward(W_orig,o)[-1][:,:6],-1,1); a1=np.clip(policy_forward(Wc,o)[-1][:,:6],-1,1)
        r0.append(np.abs((a0-az)*half).mean(0)); r1.append(np.abs((a1-az)*half).mean(0))
    return np.mean(r0,0), np.mean(r1,0)
r0,r1=reactivity(tg,range(20)); print('TARGET hold: mean |theta - static intent| (rad) orig', np.round(r0,3), ' edited', np.round(r1,3), ' ratio', np.round(r1/r0,2))
r0,r1=reactivity(tr,range(100)); print('TRAIN  hold: mean |theta - static intent| (rad) orig', np.round(r0,3), ' edited', np.round(r1,3), ' ratio', np.round(r1/r0,2))
```