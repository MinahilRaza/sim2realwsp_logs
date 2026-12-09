HYPOTHESIS: In the target the policy moves the box in bursts that keep going after the forearm leaves (median 1-6 cm of drift in the 1 s after a contact run ends, vs 0.2 cm in training), and the box often moves without forearm proximity (hand or sweep contact). With clipped, delayed base commands it cannot follow up or hold. The settle failures come from these kicks pushing the box through the goal rather than from any input misreading.

The box tilt of about 5° is constant even at rest (marker-frame offset, not rocking). Pre-contact motion occurs in both environments (training 7/8/15 also move the box before near_box), so hand contact itself is not new. What is new is that the box keeps drifting after contact ends, an order of magnitude more than in training, consistent with fast arm/yaw sweeps knocking the box. Before deciding on an edit, I want to know what the policy reacts to in the target: which input groups drive its velocity outputs there and how strongly. I'll run per-group perturbation sensitivities (finite-difference forward passes, no gradients) of the velocity and arm outputs on target vs training observations. Groups: base velocities, gravity, arm q/qd, ee_to_box, box_rot, goal_rel, last_action, goal-yaw features. If feedback from base velocity or last_action is strong, the slower, delayed robot response feeds back into the commands, and that pathway would be an edit candidate. If the outputs are dominated by ee_to_box/box_rot/goal, the policy is essentially a geometric controller and the fix should act on output gain.

```python
groups={g:OBS_FIELDS[g] for g in OBS_FIELDS}
print(groups)
def sens(obs, eps_scale):
    base=policy_forward(W,obs)[-1]
    out={}
    for g,sl in groups.items():
        o=obs.copy(); sd=eps_scale[g]
        o[:,sl]=o[:,sl]+sd
        d=policy_forward(W,o)[-1]-base
        out[g]=np.abs(d).mean(0)
    return pd.DataFrame(out).T
# perturb each group by 10% of its training std (per-dimension, random sign fixed)
sd_tr=tr_obs.std(0)
rng=np.random.default_rng(1); sgn=rng.choice([-1,1],46)
eps={g:(0.1*sd_tr*sgn)[sl] for g,sl in groups.items()}
st=sens(tg_s[:5000],eps); sr=sens(tr_s[:5000],eps)
st.columns=['vx','vy','wz','sh0','sh1','el0','el1','wr0']; sr.columns=st.columns
print('TARGET sens (raw output change, 0.1 sd perturb)\n',st.round(3).to_string()); print('TRAIN\n',sr.round(3).to_string())
print('raw out |mean| target',np.round(np.abs(policy_forward(W,tg_s[:5000])[-1]).mean(0),2),' train',np.round(np.abs(policy_forward(W,tr_s[:5000])[-1]).mean(0),2))
```