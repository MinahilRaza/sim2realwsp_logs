HYPOTHESIS: the policy's velocity-feedback loop has a very small stability margin — in the surrogate even a 0.04 s delay of the filtered goal destabilizes it — so the SDK follower's extra high-frequency lag on the real robot is enough to make it oscillate; I need to verify how the 0.04 s delay actually appears in the training data to calibrate the sim control

With zero delay the sim surrogate agrees 25/25 with the recorded outcomes and reproduces the calm final speed, whereas with the documented 2-step delay it oscillates; so either the recorded training rollouts realize the delay differently from my implementation or the surrogate's tracking model exaggerates lag. I check directly in the training arrays how `reference_goal` relates to `filtered_goal` (which shift gives equality) and how `arm_q` relates to `reference_q` (fit lag/tau again on these arrays, including the 1-step alignment), so the sim control uses the delay structure that is actually in the data. Confirmation: reference_goal[t] equals filtered_goal[t−k] for a specific k (k=2 if the 0.04 s delay is applied as documented), and the joint tracking is a near-exact follower; whichever structure I find will be used for the sim control.

```python
e=5; L=tr['length'][e]
fg = tr['filtered_goal'][e,:L]; rg = tr['reference_goal'][e,:L]
for k in range(0,5):
    diff = np.abs(np.clip(fg[:L-k],LOW,UP) - rg[k:]).max()
    print(f"shift k={k}: max|clip(filtered_goal[t-k]) - reference_goal[t]| = {diff:.5f}")
# reference_q vs arm_q alignment
rq = tr['reference_q'][e,:L]; aq = tr['arm_q'][e,:L]
for k in range(0,4):
    print(f"ref_q[t] vs arm_q[t+{k}]: rms {np.sqrt(np.mean((rq[:L-k]-aq[k:])**2)):.4f}")
# obs arm_q (hist5) at step t vs arm_q array (end of step t-1)?
oq = tr['obs'][e,:L,OBS_FIELDS['hist5_arm_q_rel']][:, :6] + DEFAULT7[:6]
print("obs q[t] vs arm_q[t-1]:", np.abs(oq[1:]-aq[:-1]).max(), " vs arm_q[t]:", np.abs(oq-aq).max())
# does the reference generator reproduce reference_q from reference_goal? (check my understanding of ref gen in sim)
ref = wrap.ArmReferenceGenerator(LOW, UP, dt=0.02); ref.reset(rq[0]); ref.v = tr['reference_qd'][e,0].copy()
sim_q=[rq[0]]
for t in range(1,L):
    ref.goal = rg[t]; ref.q, ref.v = ref._advance(ref.q, ref.v, ref.goal, 0.02); sim_q.append(ref.q.copy())
sim_q=np.array(sim_q); print("ref gen replica vs recorded reference_q: max abs diff", np.abs(sim_q-rq).max())
# pd_target vs reference_q
print("pd_target vs reference_q max diff:", np.abs(tr['pd_target'][e,:L]-rq).max())
# the action filter: filtered_goal[t] = 0.5 filtered_goal[t-1] + 0.5 des[t]?
des = CENTER + np.clip(tr['actions'][e,:L,:6],-1,1)*HALF
print("filter check:", np.abs(fg[1:] - (0.5*fg[:-1]+0.5*des[1:])).max(), " alt (des[t-1]):", np.abs(fg[1:] - (0.5*fg[:-1]+0.5*des[:-1])).max())
```