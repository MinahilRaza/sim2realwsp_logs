HYPOTHESIS: The near-goal 4–5 Hz oscillation comes from too much high-frequency feedback gain in the policy's velocity pathways for the robot's command path. The gripper joint-velocity input (f1x qd), which is ~7× noisier or more active on the robot (std 0.20–0.24 rad/s vs 0.03 in training) and feeds strongly into the wr1 action, may be an additional, observation-side driver of the wr1 oscillation.

Edit A (κ = 0.6 on all velocity columns) brings the target loop eigenvalue from 1.13 to 0.71 (training 0.86 → 0.52), with no low-frequency crossing near 1. Actions at slow, near-goal training states change by only 0.014 rad on average, so the rest equilibrium is preserved. The new finding is that f1x qd has a large sensitivity on the wr1 action (0.24 normalized per rad/s summed over frames). At the robot's f1x-velocity level that alone could swing the wr1 command by ~0.16 rad. Next I will check whether the robot's f1x velocity is real gripper motion or measurement noise. I will compare it with the finite difference of the f1x position, look at it during approach versus hold and in the first steps of a rollout (before any oscillation), and inspect its spectrum. If it is large broadband noise from the start, it is a separate observation mismatch that the policy over-reads and that deserves its own targeted edit.

```python
for k in [1,2,5,9]:
    dfk=logs[k]; L=len(dfk)
    q6=dfk['arm_q[6]'].values; qd6=dfk['arm_qd[6]'].values; lt=dfk['loop_t'].values
    fd=np.diff(q6)/np.diff(lt)
    d=dfk['dist_tip_goal'].values; n0=int(np.argmax(d<0.05))
    print(k,'f1x q mean %.4f std %.4f | qd std first20 %.3f, approach %.3f, hold %.3f | fd std approach %.3f hold %.3f | corr(qd,fd) %.2f'%(
        np.nanmean(q6), np.nanstd(q6), np.nanstd(qd6[:20]), np.nanstd(qd6[:n0]), np.nanstd(qd6[n0:]), np.nanstd(fd[:n0]), np.nanstd(fd[n0:]),
        np.corrcoef(qd6[1:-1][np.isfinite(fd[:-1])], fd[:-1][np.isfinite(fd[:-1])])[0,1]))
    print('   f1x qd first 25:', np.round(qd6[:25],2))
    print('   f1x q  first 25 (mrad):', np.round((q6[:25]-q6[0])*1000,1))
# training f1x qd
o=tr['obs'][1,:400]; print('train f1x qd first 25', np.round(o[:25,F['hist5_arm_qd'].start+6],3))
# spectrum of f1x qd in target hold
k=1; dfk=logs[k]; d=dfk['dist_tip_goal'].values; n0=int(np.argmax(d<0.05))
x=dfk['arm_qd[6]'].values[n0:-1]; x=x-x.mean(); f=np.fft.rfftfreq(len(x),0.0218); P=np.abs(np.fft.rfft(x))**2
print('f1x qd spectrum peak', f[np.argmax(P[1:])+1], 'share 3.5-6Hz', P[(f>3.5)&(f<6)].sum()/P.sum())
x5=dfk['arm_qd[5]'].values[n0:-1]; print('corr f1x qd with wr1 qd in hold', np.corrcoef(x,x5[:len(x)])[0,1], ' with wr0 qd', np.corrcoef(x, dfk['arm_qd[4]'].values[n0:-1])[0,1])
```