HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasps fail because the arm moves during the longer closing (E1 restores the policy's finger-velocity brake). Releases come about 10–15 steps late because the command must unwind from "fully closed", so the arm carries the carton past the compartment edge. Routing the policy's own late-carry unit 76 into the gripper output can supply the missing lead.

Unit 76 behaves like a "carton lifted high and approaching the compartment" detector: it correlates with carton height (0.80) and y (0.67) while held. In both environments it switches on sharply about 21 steps before the open command (median −0.61 at t−24 → +0.87 at t−20) and stays near +1 until release. This timing gives room for a lead of about 10 steps. In training the a7 pre-activation is ≈2.0 at t−12 and ≈1.7 at t−10. So a readout change that moves a7 by about −1.9 when unit 76 is on (from baseline −0.95 to +1) should move the open command about 10 steps earlier, roughly the measured extra latency (17 vs 5 steps). The edit is W2[7,76] += −1.0 with b2[7] += −0.95, which leaves a7 unchanged at the unit's resting value. The risk is that unit 76 is also active outside the release window in 5.7% (train) and 16.7% (target) of steps. If any of that happens while the carton is held early in the carry, it would cause spurious drops. I will build the combined candidate E1 + R76 and measure on all episodes: the shift of the open command, spurious sustained opens while holding before the late carry, the change in close timing at grasp, and where the outside activations of unit 76 occur.

```python
def make_R(Wb,u=76,dw=-1.0,base=-0.95):
    W2_=dict(Wb); w2=Wb['W2'].copy(); b2=Wb['b2'].copy()
    w2[7,u]+=dw; b2[7]+=dw*(-base)*(-1)  # c = dw*0.95? -> we want dw*h + c = 0 at h=base -> c=-dw*base
    b2[7]=Wb['b2'][7]-dw*base
    W2_['W2']=w2; W2_['b2']=b2; return W2_
WC=make_R(WE1)
print('check: a7 change at h=-0.95:', -1.0*(-0.95) + (WC['b2'][7]-WE1['b2'][7]) )
def open_cmd(pre,s0):
    for t in range(s0,497):
        if (pre[t:t+3]<0).all(): return t
    return None
def eval_release(Wx,label):
    for nm,d in [('TR',tr),('TG',tg)]:
        leads=[];spur=0;n=0;cd=[]
        for e in range(d['obs'].shape[0]):
            o=d['obs'][e]; p0=out_pre(W,o)[:,7]; p1=out_pre(Wx,o)[:,7]
            gs=d['phase_first_step'][e,1]; to=first_open_after_carry(d,e)
            if to is not None and gs>=0:
                c=d['phase_first_step'][e,3] if d['phase_first_step'][e,3]>=0 else d['phase_first_step'][e,2]
                s0=max(c-30,gs+5); a=open_cmd(p0,s0); b=open_cmd(p1,s0)
                if a is not None and b is not None: leads.append(a-b)
                # spurious: sustained negative (3 steps) between grasp+8 and to-25
                n+=1
                seg=p1[gs+8:max(gs+9,to-25)]
                if any((seg[t:t+3]<0).all() for t in range(len(seg)-2)) and not any((p0[gs+8:max(gs+9,to-25)][t:t+3]<0).all() for t in range(len(seg)-2)): spur+=1
            t0=first_close(d,e)
            if t0 is not None:
                def fpos(p):
                    for t in range(max(t0-40,0),min(t0+40,497)):
                        if (p[t:t+3]>0).all(): return t
                    return None
                a=fpos(p0); b=fpos(p1)
                if a is not None and b is not None: cd.append(b-a)
        leads=np.array(leads)
        print(f"{label} {nm}: open lead median {np.median(leads):.0f} p10 {np.percentile(leads,10):.0f} p90 {np.percentile(leads,90):.0f} max {leads.max()} | new spurious holds-open {spur}/{n} | close shift median {np.median(cd):.0f} p10 {np.percentile(cd,10):.0f} p90 {np.percentile(cd,90):.0f}")
eval_release(WE1,'E1')
eval_release(WC,'E1+R76')
# where is unit76 on outside the release window (target)? phases
for nm,d in [('TR',tr),('TG',tg)]:
    cnt={'grasped':0,'not grasped':0}
    for e in range(d['obs'].shape[0]):
        h=unit_trace(d,e,U); to=first_open_after_carry(d,e); m=np.ones(500,bool)
        if to is not None: m[max(to-25,0):to+6]=False
        on=m&(h>0); gr=d['phases'][e,:,1]
        cnt['grasped']+=int((on&gr).sum()); cnt['not grasped']+=int((on&~gr).sum())
    print(nm,'unit76 on outside window:',cnt)
```