HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's descent is feed-forward and independent of horizontal alignment, so in the target the fingertips reach the structure height while still inboard of the bar and the arm stalls pushing down.

The cheapest units to repurpose cost only ~0.006–0.01 mean |Δa| each, so a 5+1-unit gate per arm (10 layer-0, 2 layer-1 units) is affordable; I will verify the compound cost. Before building the gate I need its thresholds from the data: the box half-width t must be large enough that the original policy's grasp configurations (side offsets up to 3 cm, pot yaw ±60°) are mostly inside the box (gate off), yet small enough that the stall configurations (out 3.8–8.7 cm) are outside; and the "eef above the bar" threshold must separate hold-phase states (rel_up > 0) from the stall states (rel_up −1.7…−2.6 cm). I now compute these distributions: rel_x/rel_y at the first grasp in training, during the hold, and in the stalled target states, plus the rel_up distribution in hold and stall states.

```python
def relw(o,e,t,which): return o[e,t,13:16] if which==0 else o[e,t,16:19]
pf=tr['phase_first_step']
box_grasp={t:[] for t in [0.015,0.02,0.025,0.03]}; up_hold=[]; xy_hold=[]
for e in range(100):
    for which,col in [(0,2),(1,3)]:
        g=pf[e,col]
        if g>0:
            r=relw(o_tr,e,g,which)
            for t in box_grasp: box_grasp[t].append((abs(r[0])<t)&(abs(r[1])<t))
    hold=np.where(tr['phases'][e,:,5])[0]
    for which in [0,1]:
        for t_ in hold[::10]:
            r=relw(o_tr,e,t_,which); up_hold.append(r[2]); xy_hold.append(max(abs(r[0]),abs(r[1])))
up_hold=np.array(up_hold); xy_hold=np.array(xy_hold)
print('fraction of training first-grasp states inside box:', {t:round(float(np.mean(v)),2) for t,v in box_grasp.items()})
print('hold-phase rel_up (cm): pct 1/5/50/95/99', np.percentile(100*up_hold,[1,5,50,95,99]).round(2), ' max|xy| pct 50/90:', np.percentile(100*xy_hold,[50,90]).round(2))
# stalled target states: approach states with |eef motion| tiny, t 20..100, no grasp yet
stall_up=[]; stall_xy=[]
for i in range(20):
    for which,col,eefc in [(0,2,54),(1,3,104)]:
        g=tg['phase_first_step'][i,col]; tmax = g if g>0 else 500
        for t_ in range(20,min(tmax,200),5):
            v=np.linalg.norm(o_tg[i,t_+1,eefc:eefc+3]-o_tg[i,t_,eefc:eefc+3])
            r=relw(o_tg,i,t_,which)
            if v<0.0005 and np.linalg.norm(r)<0.12: stall_up.append(r[2]); stall_xy.append(max(abs(r[0]),abs(r[1])))
stall_up=np.array(stall_up); stall_xy=np.array(stall_xy)
print('stalled target states n=%d: rel_up cm pct 5/50/95'%len(stall_up), np.percentile(100*stall_up,[5,50,95]).round(2), ' max|xy| cm pct 5/50:', np.percentile(100*stall_xy,[5,50]).round(2))
print('sigma rel cols 13-18:', sd[13:19].round(4), 'mu', mu[13:19].round(4), 'clip_obs', NORM['clip_obs'])
with open('/work/notes.md','a') as f:
    f.write("""
## Diagnosis (runs 41-56)
- Target pot body is 1.2x bigger (centre z 0.884 vs 0.870; handles 2.8cm higher (0.958 vs 0.930) and 1.4cm further out (16.9 vs 15.5cm); handle loop unchanged).
- Initial states identical for matched seeds. Failures = reach failures: eef descends on a feed-forward profile (z~0.978 by t=15 in both envs), fingertips land on loop/bar/wall top
  while 4-9cm inboard of the bar; arm stalls (policy commands 10-45mm/step out & 10-30 down, actual motion <0.5mm/step). Stall states: rel_up -1.7..-2.6cm, out 3.8-8.7cm.
- Network: Cartesian height inputs (pot z, handle z, eef z) ~ignored (|da|<0.02 for 2.8cm shift). Joint pos feedback only on q2 (arm0), q0,q4 (arm1). Horizontal servo on rel vector
  (2.9/4.5 mm/step per cm). Vertical command ~ -15..-20 mm/step in ALL rel_out bins during approach (no wait-until-aligned). Scaling rel horiz cols k=2 only changes up/out ratio -1.04->-0.73.
- Plan: gated hover (repurpose cheapest units: layer0 7,20,230,88,221,118,124,223,169,177 ; layer1 150,155): gate on when (|rel_x|>t or |rel_y|>t) and rel_up<-thr -> add +z joint action.
""")
```