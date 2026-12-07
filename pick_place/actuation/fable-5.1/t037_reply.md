HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The surrogate chatters somewhat more than the real system in the pre-grasp phase (gripper command flip rate 0.27 vs 0.17), which explains its pessimism, but there is no identifiable plant mismatch — the divergence is chaotic amplification of the bang-bang policy. I will therefore use the surrogate only statistically, as a relative comparison between candidate edits on the same 100 initial states in both plant models. First the baseline: the original policy in the training plant and in the target plant from all 100 training initial states (success, grasp/lift/place rates, grasp height); then candidate A (joint_vel input scaled by 1.3/1.6/2.0 via W0 columns with the b0 correction) with the prediction that the target-plant close height and success improve while the training-plant numbers stay similar.

```python
def run_batch(Wp, AB, d, E=100, T=500, starts=None):
    S=TaskSurrogate(AB, d, Wp); rows=[]
    for e in range(E):
        obs0 = tr['obs'][e,0] if starts is None else starts[e]
        r=S.run(obs0, T=T, Wpol=Wp)
        O=r['O']; A=r['ACT']; cs=close_stats(O,A)
        rows.append(dict(succ=r['success'], grasp=r['first'][1], lift=r['first'][2], carry=r['first'][3], place=r['first'][4], t_close=cs[0], dz_close=cs[1], dxy_close=cs[2]))
    df=pd.DataFrame(rows)
    return dict(succ=df.succ.mean(), grasp=(df.grasp>=0).mean(), lift=(df.lift>=0).mean(), place=(df.place>=0).mean(), t_grasp=df.grasp[df.grasp>=0].median(), dz_close=df.dz_close.median(), dxy_close=df.dxy_close.median()), df
def report(label, res): print(f"{label:28s} succ {res['succ']:.2f} grasp {res['grasp']:.2f} lift {res['lift']:.2f} place {res['place']:.2f} | t_grasp {res['t_grasp']:.0f} dz_close {res['dz_close']:.3f} dxy_close {res['dxy_close']:.3f}")
t0=time.time()
base_tr, dfb_tr = run_batch(W, AB_tr2, 0); report('ORIGINAL train-plant', base_tr)
base_tg, dfb_tg = run_batch(W, AB_tg2, 2); report('ORIGINAL target-plant', base_tg)
print('time', time.time()-t0)
results={'orig':(base_tr,base_tg)}
for sv in [1.3, 1.6, 2.0]:
    Wn=make_edit(sv)
    r_tr,_=run_batch(Wn, AB_tr2, 0); r_tg,_=run_batch(Wn, AB_tg2, 2); results[f'A sv={sv}']=(r_tr,r_tg)
    report(f'A sv={sv} train-plant', r_tr); report(f'A sv={sv} target-plant', r_tg)
```