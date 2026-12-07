HYPOTHESIS: The target gripper's command slews about 4x more slowly. The fix needs two parts: (1) the arm must wait while the fingers close at grasp, by restoring the learned finger-velocity brake, and (2) the open command must come earlier at release to cover the extra ~10–15-step opening delay.

The a7 sensitivity shows the open decision is spread over many inputs: joint velocities/accelerations, carton position and relative position each contribute about 0.1–0.2 per 0.5 std. There is no single position input that could cleanly be shifted to anticipate. The pre-activation itself declines smoothly through release, from +2.3 at t−15 to +1.55 at t−8 and 0 at about t−2. A uniform shift of the gripper output bias b2[7] would therefore move the open command earlier by a predictable number of steps. Because robosuite's gripper integrates only the sign of a7 (an assumption, consistent with the linear target ramps), the magnitude of a7 does not matter, only where it crosses zero. The risks are a later close command at grasp and spurious releases wherever the pre-activation dips during the carry. I will quantify all three on every recorded episode (train and target) for shifts of −0.5 to −2.5: open-command lead, close-command delay, and the number of holding-phase steps that would flip to "open". A shift that gives about 8–12 steps of lead with no spurious mid-carry flips would be a viable release fix. Otherwise I need a unit-level release pathway.

```python
def a7pre_ep(d,e): return out_pre(W,d['obs'][e])[:,7]
def transitions(pre,d,e,delta):
    p=pre+delta
    gfs=d['phase_first_step'][e,1]; t_open=first_open_after_carry(d,e)
    res={}
    if t_open is not None:
        # new open: first step from carry-start where p<0 for 3 consecutive steps
        c=d['phase_first_step'][e,3] if d['phase_first_step'][e,3]>=0 else d['phase_first_step'][e,2]
        s0=max(c-30,0); newt=None
        for t in range(s0,495):
            if (p[t:t+3]<0).all(): newt=t;break
        res['open_lead']=(t_open-newt) if newt is not None else None
    if gfs>=0 and t_open is not None:
        hold=p[gfs+10:max(gfs+11,t_open-15)]
        res['hold_neg_steps']=int((hold<0).sum()); res['hold_min']=float(hold.min()) if hold.size else None
    return res
for delta in [-0.5,-1.0,-1.5,-2.0,-2.5]:
    leads=[];negs=[];mins=[];closedelay=[]
    for d in [tr,tg]:
        for e in range(d['obs'].shape[0]):
            pre=a7pre_ep(d,e); r=transitions(pre,d,e,delta)
            if r.get('open_lead') is not None: leads.append(r['open_lead'])
            if 'hold_neg_steps' in r: negs.append(r['hold_neg_steps']); mins.append(r['hold_min'])
            # close delay: first sustained (3 steps) positive pre before/at grasp
            t0=first_close(d,e)
            if t0 is not None:
                def fpos(p):
                    for t in range(max(t0-40,0),min(t0+40,497)):
                        if (p[t:t+3]>0).all(): return t
                    return None
                a=fpos(pre); b=fpos(pre+delta)
                if a is not None and b is not None: closedelay.append(b-a)
    leads=np.array(leads); negs=np.array(negs)
    print(f"delta {delta}: open lead steps median {np.median(leads):.0f} p10 {np.percentile(leads,10):.0f} p90 {np.percentile(leads,90):.0f} | close delay median {np.median(closedelay):.0f} p90 {np.percentile(closedelay,90):.0f} | episodes with neg steps during hold {int((negs>0).sum())}/{len(negs)}, total {negs.sum()}, min hold pre {np.min(mins):.2f}")
```