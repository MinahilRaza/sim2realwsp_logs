HYPOTHESIS: the target's +1 cm world-x bias on the observed pot/handle position (plus 3 mm white noise) makes robot0 chase an apparent lateral error whose learned response is coupled into forward/upward motion and a weaker close command, so robot0 stops too high and misses or only marginally grasps the bar; robot1's response to the same bias is a pure lateral shift.

Fix A behaves exactly as predicted: with the first-layer bias shifted, the policy's actions on the recorded (biased, noisy) pre-contact target observations match the original policy's clean-observation actions with zero mean error (max residual mean 0.004 vs 0.099 before), the remaining scatter equals the pure noise effect, and on 659 recorded robot0 approach states the fix commands 1.3 mm/step more descent, 2–3 mm/step less of the spurious +x/+y drift, and a 0.05 higher close command. Before saving, I check whether the remaining white noise matters in the later phases (grasp onset and holding): on training grasp-onset and hold-phase states I add 3 mm noise and measure how often the gripper commands would flip sign and how much the commanded eef motion jitters; I also save notes. If the hold-phase gripper commands are saturated and the jitter is ~1 mm/step, the noise is benign and Fix A alone addresses the cause.

```python
def phase_states(data, ks, col, min_run=50):
    Os=[]
    for k in ks:
        idx=np.where(data['phases'][k][:,col])[0]
        if len(idx)>=min_run: Os.append(data['obs'][k][idx])
    return np.concatenate(Os)
Oh = phase_states(tr, range(100), 5)
A0 = policy_act(W, Oh); An = policy_act(W, add_noise_batch(Oh, seed=1))
print('hold phase (train, n=%d): grip0 cmd mean %.3f p5 %.3f frac<0 %.4f | with noise: mean %.3f frac<0 %.4f, sign flips %.4f' % (len(Oh), A0[:,7].mean(), np.percentile(A0[:,7],5), (A0[:,7]<0).mean(), An[:,7].mean(), (An[:,7]<0).mean(), ((A0[:,7]>0)!=(An[:,7]>0)).mean()))
print('                          grip1 cmd mean %.3f p5 %.3f frac<0 %.4f | with noise: frac<0 %.4f, sign flips %.4f' % (A0[:,15].mean(), np.percentile(A0[:,15],5), (A0[:,15]<0).mean(), (An[:,15]<0).mean(), ((A0[:,15]>0)!=(An[:,15]>0)).mean()))
for rob in (0,1):
    d0=cmd_disp(Oh[::5], A0[::5], rob); dn=cmd_disp(Oh[::5], An[::5], rob)
    print(f'  robot{rob} hold-phase cmd disp rms (mm) clean {1000*np.sqrt((d0**2).mean(0)).round(2)}  noise-induced change rms {1000*np.sqrt(((dn-d0)**2).mean(0)).round(2)}')
# target hold-phase gripper command stats for comparison
Oht = phase_states(tg, range(20), 5)
At = policy_act(W, Oht)
print('hold phase (target, n=%d): grip0 frac<0 %.4f p5 %.3f | grip1 frac<0 %.4f p5 %.3f' % (len(Oht), (At[:,7]<0).mean(), np.percentile(At[:,7],5), (At[:,15]<0).mean(), np.percentile(At[:,15],5)))
with open('/work/notes.md','a') as f:
    f.write("""
## Diagnosis (runs 3-14)
- Target env: observed pot_pos has constant bias (+0.0099, -0.0002, -0.0001) m (world x, ~1cm) and white noise std ~2.9mm/axis (lag1 autocorr ~0), stationary over the episode. Propagated identically to handle0/1_xpos and gripper*_to_handle*. pot_quat exact, robots exact. Pure observation perturbation.
- Grasp tolerance (train, handle frame at close onset): success z = -0.0 +-0.8cm; fail z=+0.9+-1.4cm (too high). Target robot0 failed closes at z=+0.9..+3.0cm.
- Counterfactual (run 12, FK Jacobian model rms 0.1mm): +1cm x bias on 2576 clean robot0 approach states -> cmd eef disp change (+3.3,+2.1,+1.2)mm/step (less descent), grip cmd -0.057; robot1: (+6.1,+0.6,+0.4) pure lateral. Linear in bias. Noise 3mm: ~1mm/step rms, grip 0.05 rms.
## Fix A (run 15): b0 -= sum_i W0[:,i]*0.0099/std_i for i in x of pot_pos,handle0,handle1,g2h0,g2h1 (idx 0,7,10,13,16).
- Offline: residual mean action error on recorded target pre-contact obs vs clean ~0 (was up to 0.099); exact on train+bias states (9e-8).
""")
```