HYPOTHESIS: The target environment has a 2-step (100 ms) action delay and a softer arm controller (drive force per unit action about halved, damping about 0.67x, i.e. kp 50 → about 25 with critical damping); the resulting slower motion shifts the policy's grasp timing, so it closes about 0.8 cm too high and holds the cube by its top edge, which leads to low holds and slips.

The vectorised dynamics fit separates the effects. The individual kp and c are not identifiable separately, but their product (drive force per unit action) and kd are: training gives kp·c ≈ 50 and kd ≈ 15.5 (documented 50 and 14.1); the target gives kp·c ≈ 22-25 and kd ≈ 9.6-12. That is kp ≈ 25 with critical damping (kd = 10), and delay 2 clearly beats delays 1 and 3 (rms 1.6e-4 vs 2.6e-4 and 3.8e-4). The episode-2 trace showed that in the target the policy flips a7 positive at g2c_z ≈ -3.0 cm instead of about -2.2 cm, and the slower arm then descends only about 0.5 cm during finger closure instead of about 1 cm. To confirm across episodes I'll measure the close threshold and the final held offset (cube z minus eef z) for all matched episodes. Then I'll run counterfactual forward passes on target observations near the close decision, scaling joint_vel by √2 (training-equivalent speed) and modifying joint_acc, to see which inputs drive the early close. If scaling velocities moves the threshold back toward -2.2 cm, the input pathway is the cause and a velocity-reading fix is justified.

```python
def grasp_stats(d, e):
    o=d['obs'][e]; a=d['actions'][e]; gz=o[:,9]; op=o[:,56]-o[:,57]; z=o[:,2]
    dist=np.linalg.norm(o[:,7:10],axis=1)
    # first sustained close: a7>0 for >=3 of next 4 steps while near cube (dist<0.06)
    tc=None
    for t in range(1,480):
        if dist[t]<0.07 and a[t,7]>0 and (a[t:t+4,7]>0).sum()>=3: tc=t; break
    tl=np.argmax(z>0.84) if (z>0.84).any() else None
    hold_off = (z[-50:]-o[-50:,47]).mean()
    vz = (o[tc,47]-o[tc-2,47])/2 if tc else np.nan
    return dict(t_close=tc, gz_close=gz[tc]*100 if tc else np.nan, vz_mm=vz*1000, gz_settle=gz[tc+10]*100 if tc else np.nan,
                hold_off_cm=hold_off*100, success=bool(d['success'][e]))
rows=[]
for e in range(20):
    rows.append(dict(env='tr',ep=e,**grasp_stats(tr,e))); rows.append(dict(env='tg',ep=e,**grasp_stats(tg,e)))
G=pd.DataFrame(rows); print(G.round(2).to_string())
print(G.groupby('env')[['gz_close','vz_mm','gz_settle','hold_off_cm']].median().round(2))
```