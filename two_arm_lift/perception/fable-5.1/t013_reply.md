HYPOTHESIS: the target's +1 cm world-x bias on the observed pot/handle position (plus 3 mm white noise) makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops 1–2 cm above the handle bar and misses the grasp; robot1's response to the same bias is a pure lateral shift, so it still grasps.

The counterfactual on 2576 clean approach-phase states of robot0 shows the +1 cm bias changes its commanded per-step eef displacement by (+3.3, +2.1, +1.2) mm (less descent, more forward) and lowers its gripper command by 0.057, linearly in the bias (−1 cm gives the mirror image, +2 cm doubles it); for robot1 the same bias gives (+6.1, +0.6, +0.4) mm, an almost pure lateral shift. The white noise changes the commanded displacement by only ~1 mm rms and the gripper command by 0.05 rms, so the bias is the main cause. Before editing, I verify that the perturbation is stationary over the whole episode (noise std and z-mean of pot_pos in target episodes where the pot was never lifted and its quaternion stayed constant; first-difference noise in the hold phase of successes), since the bias-compensation edit assumes a constant offset.

```python
# stationarity of noise: compare first-difference std of pot_pos late in episode
for env,data,ks in (('train',tr,list(seeds)),('target',tg,list(range(20)))):
    fd = np.concatenate([np.diff(data['obs'][k][300:500,0:3],axis=0) for k in ks])
    print(env, 'late-episode first-diff std of pot_pos (mm):', (1000*fd.std(0)).round(2))
# never-lifted target episodes with constant quaternion: pot z mean/std and x drift over the episode
for k,s in enumerate(seeds):
    o=tg['obs'][k]
    if tg['phase_first_step'][k][4] < 0:
        qconst = np.abs(o[:,3:7]-o[0,3:7]).max()
        dx = o[:,0]-tr['obs'][s][0,0]
        print(f"seed {s}: never lifted, quat max change {qconst:.4f}; pot z mean {o[:,2].mean():.4f} std {o[:,2].std()*1000:.2f}mm; dx mean by quarter {[round(dx[i*125:(i+1)*125].mean(),4) for i in range(4)]}, dy {[(o[i*125:(i+1)*125,1]-tr['obs'][s][0,1]).mean().round(4) for i in range(4)]}")
```