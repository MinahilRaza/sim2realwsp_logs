HYPOTHESIS: The target arm responds 2 steps late and about 0.7× as fast. The policy closes the gripper earlier relative to the cube (about 1.9 cm above the centre vs 0.8 cm in training), which gives high, weak grasps. But reading joint velocity is only a minor contributor (rescaling it moved the close onset by only about 1 step), so the main trigger must be another input difference.

Run 46 refutes velocity misreading as the main driver of early closing. Scaling target joint_vel by 1.43 shifted the recomputed close onset by +0.2 steps on average. Scaling training velocities by 0.7 advanced it by only about 1 step. Run 46 also confirms that recorded actions equal the policy output at the same step (the recomputed onset matched exactly), so the delay is in the plant, not the logging. To find what makes the policy close earlier, I will do a matched-geometry swap test. For each target episode, I take the states in the 3 steps around close onset and find the state in the matched training episode (same initial conditions) with the nearest gripper-to-cube vector. I then transplant each input group from the training state into the target observation and measure how far the a7 pre-activation moves toward the training value. The group whose swap removes most of the target–train a7 gap is the causal pathway; if no single group dominates, the difference comes from a distributed configuration change.

```python
groups=list(F.keys())
def swap_analysis(eps, offsets=(-3,-2,-1,0)):
    res={g:[] for g in groups}; base=[]; trv=[]
    for e in eps:
        ot=tg['obs'][e]; orr=tr['obs'][e]
        tc=onset_from_a7(tg['actions'][e][:,7]); tcr=onset_from_a7(tr['actions'][e][:,7])
        if tc is None or tcr is None: continue
        for off in offsets:
            t=tc+off
            g2c=ot[t,F['gripper_to_cube_pos']]
            cand=np.arange(max(0,tcr-40),tcr+3)
            dd=np.linalg.norm(orr[cand][:,F['gripper_to_cube_pos']]-g2c,axis=1)
            tm=cand[np.argmin(dd)]
            o_t=ot[t:t+1]; o_r=orr[tm:tm+1]
            p_t=pre_out(W,o_t)[0,7]; p_r=pre_out(W,o_r)[0,7]
            base.append(p_t); trv.append(p_r)
            for g in groups:
                o2=o_t.copy(); o2[:,F[g]]=o_r[:,F[g]]
                res[g].append(pre_out(W,o2)[0,7]-p_t)
    base=np.array(base);trv=np.array(trv)
    print(f"n={len(base)} target pre-a7 mean {base.mean():.3f}, matched-train pre-a7 mean {trv.mean():.3f}, gap {np.mean(trv-base):+.3f}")
    df=pd.DataFrame({g:[np.mean(res[g]),np.std(res[g])] for g in groups},index=['mean_change','sd']).T
    return df.round(3)
print(swap_analysis(range(20)).to_string())
```