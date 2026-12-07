HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasps fail because the arm moves during the longer closing (E1 restores the finger-velocity brake). Releases come about 10–15 steps late, so the arm carries the carton past the compartment edge. Routing late-carry unit 76 into the gripper output (R76) supplies most of that lead.

The R76 readout edit behaves as designed on most episodes. The open command moves a median 9 steps earlier in training and 8 in the target (p10–p90 of 6–12 and 5–18), matching the measured extra unwinding delay of about 10–12 steps. Close timing at grasp is unchanged (median 0), and E1 alone does not move the open command. The concern is 4 of 67 training episodes with a new sustained "open" while holding before the late carry (one with a 57-step lead), because unit 76 is on in 760 grasped training steps outside the release window. I will inspect those 4 cases. If the carton is already near or over the compartment at the new open time (a long hover), an early drop may still land inside. If it is still over the start bin or mid-path, R76 needs a more selective gate, such as a smaller weight or combining unit 76 with a position-specific unit, or it must be dropped.

```python
for e in range(100):
    o=tr['obs'][e]; p0=out_pre(W,o)[:,7]; p1=out_pre(WC,o)[:,7]
    gs=tr['phase_first_step'][e,1]; to=first_open_after_carry(tr,e)
    if to is None or gs<0: continue
    s,eend=gs+8,max(gs+9,to-25)
    b_new=None
    for t in range(s,eend-2):
        if (p1[t:t+3]<0).all() and not (p0[t:t+3]<0).all(): b_new=t;break
    c=tr['phase_first_step'][e,3] if tr['phase_first_step'][e,3]>=0 else tr['phase_first_step'][e,2]
    nb=open_cmd(p1,max(c-30,gs+5)); na=open_cmd(p0,max(c-30,gs+5))
    if b_new is not None or (na is not None and nb is not None and na-nb>20):
        h=unit_trace(tr,e,U)
        tt=b_new if b_new is not None else nb
        print(f"ep{e} succ{int(tr['success'][e])} grasp@{gs} carry@{tr['phase_first_step'][e,3]} orig open@{to} new open@{tt} | milk at new open {np.round(o[tt,7:10],3)} at orig open {np.round(o[to,7:10],3)} | h76 at new {h[tt]:+.2f} | p0 {p0[tt]:+.2f} p1 {p1[tt]:+.2f} | grasped@new {int(tr['phases'][e,tt,1])}")
```