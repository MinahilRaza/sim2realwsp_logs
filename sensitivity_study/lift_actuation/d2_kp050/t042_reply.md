HYPOTHESIS: A 2-step action delay in the target environment makes the policy's feedback loop sluggish and oscillatory, which slows reaching, lowers the held lift height, and destabilises grasping.

Run 41 shows four different failure modes. Ep 1 lifts and holds, then drops near the end. Ep 2 grasps for 372 steps but holds the cube at about 0.836–0.841, just below the 0.84 threshold. Ep 4 never grasps. Ep 15 grasps, lifts briefly, then loses the cube. Across target successes the held cube sits lower (zend about 0.855 vs 0.865 in training), reach takes about 118 steps vs 85, and arm-action saturation doubles (0.17 vs 0.09). Both point to a delay-destabilised loop rather than one gripper glitch. Next I will characterise the hold phase (t > 200): eef height, cube height relative to the eef (slip), and the oscillation amplitude and frequency of joint velocities and actions. This tells me whether the lower hold height comes from the arm set point (eef lower) or from the grasp (cube slipping). Larger, lower-frequency oscillation in target with a lower mean eef z would support a loop-gain/delay explanation; same eef z with the cube lower in the hand would point to grasp quality.

```python
def phase_stats(D, idxs, t0=250, t1=500):
    rows=[]
    for e in idxs:
        o=D['obs'][e][t0:t1]; a=D['actions'][e][t0:t1]
        eef=o[:,F['eef_pos']]; cube=o[:,F['cube_pos']]
        jv=o[:,F['joint_vel']]
        # dominant oscillation freq of joint vel (sum of spectra)
        spec=np.abs(np.fft.rfft(jv-jv.mean(0),axis=0)).sum(1); fr=np.fft.rfftfreq(len(jv),0.05)
        rows.append(dict(ep=e, succ=int(D['success'][e]), eefz=round(eef[:,2].mean(),4), eefz_sd=round(eef[:,2].std(),4),
            cube_rel=round((cube[:,2]-eef[:,2]).mean(),4), cubez=round(cube[:,2].mean(),4),
            gq=round(o[:,F['gripper_qpos']][:,0].mean(),4), a7=round(a[:,7].mean(),2),
            jv_rms=round(np.sqrt((jv**2).mean()),3), a_rms=round(np.sqrt((a[:,:7]**2).mean()),3),
            fpeak=round(fr[np.argmax(spec[1:])+1],2), a_sat=round((np.abs(a[:,:7])>0.99).mean(),2)))
    return pd.DataFrame(rows).set_index('ep')
pt=phase_stats(tg,range(20)); pr=phase_stats(tr,range(20))
print("TARGET hold phase t250-500"); print(pt.to_string())
print("TRAIN hold phase"); print(pr.to_string())
print("TRAIN all 100 mean:"); print(phase_stats(tr,range(100)).mean().round(4).to_string())
```