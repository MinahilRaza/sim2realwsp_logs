HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The training straddle/gate-on states are almost all from episode 97 (arm stuck on the bar top for 391 steps, never grasped) plus brief bar-top pauses in a few successful episodes, so the gate does not interfere with genuine descents into the straddle. The real risk of the hop design is the outward travel per hop (~4–6 cm with v=40 and a hop top at −3.5 cm): since the fingers sit ±2.8 cm diagonally around the grip site, the straddle window is only ≈±1.3 cm in "out", so hops must be short (≤2 cm travel) so the hand creeps outward and lands in the window or on the bar top (re-hop) rather than past the bar. I therefore shorten the hop (band −3.0…−1.0 cm, so the hop top is only ~0.5–1 cm above the resting level, still 0.3 cm above the rim) and make the lift-off faster (v=50 mm/step), and relax the lifted threshold to 0.92 (hold-phase pot z ≥0.97; pre-grasp tilt reached 0.904). I rebuild, re-run the same checks (stall coverage, net upward intent, training phase activity) and estimate hop travel from the measured response ratio.

```python
Wc2=build(v=0.050, band=(-0.030,-0.010), lift_thr=0.92)
on2,res2,gon2,da2=eval_edit(Wc2)
gon_e2=gon2.reshape(100,500); print('train episodes: mean gate-on steps (succ) %.1f (fail) %.1f'%(gon_e2[succ_tr].sum(1).mean(),gon_e2[~succ_tr].sum(1).mean()))
# stall coverage detail: fraction of stall states by rel_up bins covered
ups=np.array([relw(o_tg,i,t,w)[2] for i,t,w in stall])
for lo,hi in [(-0.035,-0.03),(-0.03,-0.025),(-0.025,-0.02),(-0.02,-0.015),(-0.015,-0.01),(-0.01,0.0),(0.0,0.01)]:
    m=(ups>=lo)&(ups<hi); print(f'  stall rel_up [{100*lo:+.1f},{100*hi:+.1f}) cm: n={m.sum():3d}, gate on {on2[m].mean() if m.sum() else float("nan"):.2f}')
# crude hop travel estimate: ascent from stall level u0 to band bottom, descent back; response ratio 0.14; outward 20 mm/step intended
def hop_travel(u0, top, v_up_int, v_down_int=19.0, out_int=20.0, ratio=0.14, lag=2):
    up_steps = (u0-top)/ (v_up_int*ratio) + lag; down_steps=(u0-top)/(v_down_int*ratio)+lag
    return (up_steps+down_steps)*out_int*ratio, up_steps+down_steps
for u0 in [17,25]:
    for top,vnet in [(35,8.7),(30,res2[on2,2].mean())]:
        tr_,st_=hop_travel(u0,top,vnet); print(f'stall level -{u0}mm, hop top -{top}mm, net up {vnet:.1f}: hop ~{st_:.0f} steps, outward travel ~{tr_:.1f} mm')
```