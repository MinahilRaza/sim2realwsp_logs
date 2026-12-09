HYPOTHESIS: The causes are the ±0.15 per-axis velocity clip (direction distortion in 58% of steps) plus 2-4 times more base latency; Fix A (velocity outputs × 0.5, last_action inputs × 2) is the cause-level correction for the clip.

The anticipation idea fails the offline test. Predicting ee_to_box over the lag window from the measured base velocity barely improves on assuming no change (mean error 0.0247 → 0.0239 m at 0.1 s, and worse at 0.32 s). The policy's decisions at t + τ are matched no better by its decisions on the predicted geometry than on the current one (sign agreement 0.940 → 0.942). So the geometry changes the policy reacts to are driven by arm and box motion, not by predictable base motion, and an input-side latency predictor is rejected. I'll consider one more refinement of Fix A on the input side. Under Fix A the base moves at exactly half the training speed, so doubling the policy's reading of base vx, vy and yaw rate (W0 columns 0, 1, 5) would make its velocity perception consistent with that time-scaled view. I'll check (a) whether doubled target velocities stay within the training input range, since gait oscillation could be amplified out of distribution, and (b) how much this changes actions. If the change is tiny or pushes inputs out of distribution, I'll leave it out and keep Fix A minimal.

```python
v_tr=tr_obs[:,[0,1,5]]; v_tg=tg_obs[:,[0,1,5]]
print('train p1/p50/p99', np.round(np.percentile(v_tr,[1,50,99],0),3))
print('target p1/p50/p99', np.round(np.percentile(v_tg,[1,50,99],0),3))
print('2x target p1/p99', np.round(np.percentile(2*v_tg,[1,99],0),3))
print('frac of 2x target outside train p0.5-p99.5', np.round(np.mean((2*v_tg<np.percentile(v_tr,0.5,0))|(2*v_tg>np.percentile(v_tr,99.5,0)),0),3))
W0v=WA['W0'].copy(); W0v[:,[0,1,5]]*=2
WAv={**WA,'W0':W0v}
o2=tg_s.copy(); o2[:,34:37]*=0.5
a1=np.clip(policy_forward(WA,o2)[-1],-1,1); a2=np.clip(policy_forward(WAv,o2)[-1],-1,1)
print('effect of velocity-perception doubling on target: mean|da|',np.round(np.abs(a2-a1).mean(0),3),' sign flips vy,wz',np.round(np.mean(np.sign(a2[:,1:3])!=np.sign(a1[:,1:3]),0),3))
```