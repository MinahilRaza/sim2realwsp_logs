HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy's grasp timing (pre-shape the fingers to ~0.06-0.07 m during the descent, final close, then lift/carry as soon as the fingers stop) is calibrated to the fast training gripper, and its "fingers have stopped" signal comes from finger velocity, so with slow fingers it carries before contact.

The approach geometry shows the policy pre-closes the fingers partway (to ~0.06-0.07 m) while descending from ~9 cm above the carton centre, then closes fully at the carton. Closing "earlier" would happen while the fingertips are still above the carton top, so anticipation at the close command is not a good lever; making the arm wait until the fingers have actually closed is. Since I cannot roll out closed loop, I'll use a quasi-static check. For each target episode I take the recorded state one and two steps before the original policy began the carry. I hold the arm state fixed and advance only the gripper fields along the target closing profile (width shrinking 0.0024 m/step at qvel -0.0206 m/s per finger) down to carton width. Then I count how often the original and fix-A policies command carry (dy > 15 mm/step) or lift (dz > 5 mm/step). If fix A keeps the arm descending or holding across these states where the original carries, it supports the idea that the arm will wait for contact.

```python
def hold_check(Wt, O, e, t, v_finger=-0.0206, w_end=0.046, step=0.0024):
    o=O[e,t].copy(); w0=o[60]-o[61]
    ws=np.arange(w0, w_end, -step)
    batch=np.repeat(o[None],len(ws),0)
    batch[:,60]=ws/2; batch[:,61]=-ws/2; batch[:,62]=v_finger; batch[:,63]=-v_finger
    d,a7=intent_of(batch,Wt)
    return d, a7, ws
rows=[]
carry_on_tg={r[0]:r[4] for r in rows} 
res=[]
for e in range(20):
    f,c,wc,st,wst=classify(O_tg,A_tg,tg['phases'],e,otg_[e])
    if c is None: continue
    for back in [1,2]:
        for nm,Wt in [('orig',W_orig),('A',WA)]:
            d,a7,ws=hold_check(Wt,O_tg,e,c-back)
            res.append((tg_seed[e],back,nm,len(ws),(d[:,1]>15).mean(),(d[:,2]>5).mean(),np.median(d[:,1]),np.median(d[:,2]),(a7<0).mean()))
dfh=pd.DataFrame(res,columns=['seed','back','W','n','frac_carry','frac_lift','med_dy','med_dz','frac_a7_open'])
print(dfh.pivot_table(index=['seed','back'],columns='W',values=['frac_carry','med_dy','med_dz','frac_a7_open']).round(2).to_string())
print(dfh.groupby('W')[['frac_carry','frac_lift','med_dy','med_dz','frac_a7_open']].mean().round(3))
```