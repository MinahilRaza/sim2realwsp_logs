HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The approach descent is a saturated shoulder (joint 1) drive that ignores handle height. The gripper therefore covers the shorter vertical gap before closing the longer lateral gap, and the fingers land on the raised bar/rim.

Several layer-1 units encode the pre-grasp approach phase (e.g. 112, 191, 107: about +1 in early approach, about -0.8 on average in lift/hold). But they are noisy near the bar and in some lift/hold states (max +0.97). A gate built from them would risk weakening the lift in some states. Before building anything elaborate, I'll test the simplest edit on the identified cause: lower the shoulder (joint 1) drive of both arms by a constant D in pre-clip space (b2 rows 1 and 9), i.e. "push the descent motor less hard". In the surrogate I'll check D = 1, 1.5, 2, 2.5 on both geometries over 100 starts for:
- the crossing step,
- the radial misalignment at crossing,
- whether the gripper still descends to the bar within 80 steps.

I'll also report how the Cartesian command changes in recorded lift and hold states. A good D brings the target crossing misalignment close to training's (about -2 cm, ≥ 50% of both arms within 3 cm) and still descends.

```python
def edit_j1(Wd, D, rows=(1,9)):
    W2=copy.deepcopy(Wd); b2=W2['b2'].copy()
    for rr in rows: b2[rr]-=D
    W2['b2']=b2; return W2
def phase_cmd(Wd, SS):
    a=policy_act(Wd,SS); return [cmd_disp(SS,a,r)[:,2].mean()*1000 for r in (0,1)], [ (cmd_disp(SS,a,r)[:,0:2]*handle_axis(SS,r)).sum(1).mean()*1000 for r in (0,1)]
for D in [0,1,1.5,2,2.5]:
    Wc=edit_j1(Wt,D)
    r1,_,_=crossing_stats(Wc,init_tg,T=80); summarize(r1,f'j1 -{D} | TARGET')
    r2,_,_=crossing_stats(Wc,init_tr,T=80); summarize(r2,f'j1 -{D} | TRAIN ')
    for nm,SS in [('lift',Sl),('hold',Sh),('tg_stall',Ss)]:
        z,o=phase_cmd(Wc,SS); print(f'    {nm}: cmd z r0 {z[0]:+.1f} r1 {z[1]:+.1f} mm; outward r0 {o[0]:+.1f} r1 {o[1]:+.1f}')
```