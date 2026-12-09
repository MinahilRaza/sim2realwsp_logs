HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's slower, laggier command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9 Hz). (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The saved edit C addresses both.

The signed horizons refine the narrative. In joint space the policy leads its own motion (+0.06–0.12 s on sh0–wr0), but damps wr1 (−0.10 s). Through the fingertip velocity it damps in task space (−0.07 to −0.13 s). At low frequency these nearly cancel (net 0.00–0.03 s), except wr1, which is strongly damped (−0.22 s). So the velocity read-outs are large, partly opposing feedback terms whose sum is small when slow but large at 4–5 Hz. With the robot's extra lag, this sum becomes positive feedback, while the training plant kept it stable. "Double anticipation" is not the right description; "too much velocity-feedback gain for the added lag" is. Next I will localise this inside the network. At robot hold states I will measure, for each layer-0 unit, how much of its pre-activation fluctuation comes from the velocity columns. Then I will check what share of the policy's 5 Hz wr1 gain disappears when only the velocity inputs of the top velocity-dominated units are removed. If a minority of units carries most of it, the pathway is concentrated, which is useful evidence for the diagnosis.

```python
x_tg=S_tg[idx_tg]; pre0=policy_forward(W_orig,x_tg)[1]
dev=x_tg-x_tg.mean(0)
W0o=W_orig['W0']
vel_part=dev[:,VEL_ALL]@W0o[:,VEL_ALL].T; oth_cols=np.setdiff1d(np.arange(240),VEL_ALL); oth_part=dev[:,oth_cols]@W0o[:,oth_cols].T
vshare=vel_part.std(0)/(vel_part.std(0)+oth_part.std(0)+1e-9)
active=(pre0>-1).mean(0)   # roughly not deeply saturated
print('layer-0 units: velocity share of pre-activation fluctuation: median %.2f, units with share>0.6: %d, >0.8: %d'%(np.median(vshare),(vshare>0.6).sum(),(vshare>0.8).sum()))
order=np.argsort(-vshare)
def H_wr1_5Hz(Wd):
    Jx=jac_W(Wd,x_tg[::2]); H=H_from_J(x_tg[::2],Jx,np.array([4.9]),0.0218)
    return np.abs(H.mean(0)[0,5,5])*half[5], np.abs(np.array([H.mean(0)[0,j,j]*half[j] for j in range(6)]))
h0,hall0=H_wr1_5Hz(W_orig)
for ntop in [32,64,128]:
    Wd={k:v.copy() for k,v in W_orig.items()}
    Wd['W0'][np.ix_(order[:ntop],VEL_ALL)]=0
    h1,hall1=H_wr1_5Hz(Wd)
    print(f'zero velocity inputs of top {ntop} velocity-dominated units: diag |H| @4.9Hz {np.round(hall0,1)} -> {np.round(hall1,1)}')
print('top-10 units (index, vel share, frac active):', [(int(u), round(float(vshare[u]),2), round(float(active[u]),2)) for u in order[:10]])
```