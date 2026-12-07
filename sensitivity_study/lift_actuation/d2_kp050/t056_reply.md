HYPOTHESIS: The target plant's 2-step action delay (plus about 0.7× joint response) changes the closed-loop approach so that the gripper-close command fires about 1 cm too high and sometimes while the eef is swinging sideways. The exact trigger pathway (velocity-fluctuation leak vs. approach geometry) is still unresolved.

Run 55 only partly supports the ringing picture. In the 40 steps before contact, high-passed eef jitter is 2.7× larger in y in target, but smaller in x (0.78×) and z (0.46×), and the lateral offset at close is the same (1.39 vs 1.40 cm). Together with run 46, where scaling target joint velocities by 1.43 left close onset unchanged, this weakens the idea that velocity fluctuations trigger the early close. Since a7 at matched geometry is about −0.22 in both environments (run 47), something must push a7 from negative to positive at the target onset. I'll attribute that jump directly. For each target episode, I find the last step with a7 < −0.1 before onset and the onset step. I swap each input group of the onset observation back to its value at that earlier step and see how much of the a7 jump disappears. The same is done for training onsets as a reference. If the position groups (gripper_to_cube, eef_pos, joint_pos/cos) carry the jump, the trigger is geometric/height-based and I need to understand why the threshold is crossed higher. If velocity groups or gripper_qvel carry it, the fluctuation story stands.

```python
def jump_attr(D, idxs):
    res={g:[] for g in groups}; tot=[]; dz=[]
    for e in idxs:
        o=D['obs'][e]; a=D['actions'][e]; tc=onset_from_a7(a[:,7])
        if tc is None: continue
        prev=[t for t in range(tc-12,tc) if a[t,7]<-0.1]
        if not prev: continue
        tp=prev[-1]
        p1=pre_out(W,o[tc:tc+1])[0,7]; p0=pre_out(W,o[tp:tp+1])[0,7]
        tot.append(p1-p0); dz.append(tc-tp)
        for g in groups:
            o2=o[tc:tc+1].copy(); o2[:,F[g]]=o[tp,F[g]]
            res[g].append(p1-pre_out(W,o2)[0,7])   # part of jump due to g
    print(f"n={len(tot)} mean jump {np.mean(tot):.3f}, mean steps between {np.mean(dz):.1f}")
    return pd.Series({g:np.mean(v) for g,v in res.items()}).round(3)
a1=jump_attr(tg,range(20)); a2=jump_attr(tr,range(100))
pd.DataFrame({'target':a1,'train':a2})
```