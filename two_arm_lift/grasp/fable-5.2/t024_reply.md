HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips or forces a slow re-grasp.

Side effects of edit A are confined to states where robot0's fingers are moving: with ×2, mean action change is 0.14-0.16 there (both arms read this input) but only 0.008-0.010 for the arms and 0.003 for the grippers on the 7,527 target and 42,125 training states where the fingers are still; gripper sign decisions flip in 0.45% of target states overall (about 2% while fingers move, balanced between open and close). ×3 roughly doubles all of these. So the edit leaves reaching, lifting and holding untouched and only changes what happens while the fingers travel. To check robustness beyond the 20 recorded target starts, I will run the synthetic slow-closing test on the arrival states of all 100 training episodes (many more pot positions and rotations): fingers closing at the target rate with the arm frozen where it arrived. Prediction: unedited, the lift command is positive in most of them during closing; with ×2 it returns to what the unedited network does with training-rate fingers, and after the fingers stop the command is the same as before.

```python
def frozen_test(O_all, c0_all, full0_all, cs_all, variants, speed_list=(0.2,0.1)):
    out={}
    for e in range(O_all.shape[0]):
        f0=full0_all[e]
        if f0<=0 or f0>150: continue
        lo=max(f0-12,0); tb=lo+int(np.argmin(O_all[e,lo:f0+3,56]))
        for speed in speed_list:
            O,c,p,v = synth_seq(O_all[e,tb], speed, nsteps=28, c_start=-1.0, p_start=0.039)
            sl = slice(4,8) if speed==0.2 else slice(6,14)
            for vn,Wd in variants.items():
                l=lift_from_out(raw_out(Wd,O))[0]
                out.setdefault((speed,vn,'closing'),[]).append(l[sl].mean())
                out.setdefault((speed,vn,'stopped'),[]).append(l[-1])
    return {k:np.array(v) for k,v in out.items()}
variants={'orig':W,'A2':make_A(2.0),'A3':make_A(3.0)}
ft=frozen_test(obs_tr,c0_tr,full0_tr,cs_tr,variants)
print('frozen arrival states from 100 TRAINING episodes; n =',len(ft[(0.1,'orig','closing')]))
for k,v in ft.items():
    print(f"finger rate {k[0]} {k[1]:5s} {k[2]:8s}: lift0 mean {v.mean():+6.1f}  median {np.median(v):+6.1f}  frac>5: {(v>5).mean():.2f}  frac>0: {(v>0).mean():.2f}")
# correlation between per-state values: target-rate A2 vs train-rate orig
a=ft[(0.1,'A2','closing')]; b=ft[(0.2,'orig','closing')]
print('corr target-rate A2 vs train-rate orig:', np.corrcoef(a,b)[0,1].round(3), 'mean abs diff', np.abs(a-b).mean().round(2))
```