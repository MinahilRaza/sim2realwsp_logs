HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0099 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the policy servos its grip sites to the biased handle positions, displacing the grasp points by about 1 cm (robot0 blocked above handle0, closing on nothing, or marginal grasps that slip), while the noise alone is nearly harmless.

Run 13 tightened the estimate using the noise-free quaternion to define the untouched window (18-39 steps per episode, 552 samples): bias (0.00989, −0.00003, −0.00008) m with standard error 0.00012, the same in the first and second half of the window (0.0098 vs 0.0100), noise std 0.0029 per axis. It also showed the aiming error developing before any contact: relative to the matched training episodes, both grip sites' true offset to their handles drifts in x by −2.2 mm at step 10, −4.9 mm at step 20 and −6.3 mm at step 22 (standard error ≈0.7 mm) with y and z near zero, heading toward the full −9.9 mm; the pot quaternion stays clean late in the episode and noise shifts the mean action by less than 0.001. I will now save the input-side compensation, b0 ← b0 − W0[:, x-columns] · (0.00989 / std), which is a cause-level edit of what the first layer reads (no other tensor changes). The offline checks that should pass: (1) on all 10,000 recorded target observations the edited policy must equal the original policy applied to de-biased observations (difference < 1e-6); (2) on the first steps of real target episodes its actions must be closer to the matched training actions than the original's; (3) the reloaded saved weights must reproduce these numbers, with the action change spread over all phases rather than a few episodes.

```python
import shutil
bx_hat = 0.00989                                   # measured in run 13 (552 untouched samples, se 0.00012)
W0 = load_original('W0'); b0 = load_original('b0')
shift = W0[:, xcols] @ (bx_hat / std[xcols])       # first-layer pre-activation shift caused by the x-bias on the 5 pot-related x inputs
b0_new = (b0 - shift).astype(b0.dtype)
print('b0 dtype', b0.dtype, ' |shift| mean %.4f max %.4f ; |b0| mean %.4f' % (np.abs(shift).mean(), np.abs(shift).max(), np.abs(b0).mean()))
save_edit('b0', b0_new)
print('edited tensors:', edited())

We = current_weights()
for n in NAMES:
    print('  %s changed: %s' % (n, not np.array_equal(We[n], load_original(n))))

# check 1: equivalence on all recorded target observations
O = obs_tg.reshape(-1, 119).astype(np.float64)
O_deb = O.copy(); O_deb[:, xcols] -= bx_hat
aE = policy_act(We, O); a_deb = policy_act(W, O_deb); a_or = policy_act(W, O)
print('check 1: max |act_edit(obs) - act_orig(obs - bias)| = %.2e   (orig vs de-biased: rms %.4f, max %.3f)' % (np.abs(aE - a_deb).max(), np.sqrt(((a_or - a_deb) ** 2).mean()), np.abs(a_or - a_deb).max()))

# check 2: first steps of real target episodes vs matched training actions
for Tm in (1, 3):
    ao = policy_act(W, obs_tg[:, :Tm].reshape(-1, 119)).reshape(20, Tm, 16); ae = policy_act(We, obs_tg[:, :Tm].reshape(-1, 119)).reshape(20, Tm, 16)
    print('check 2: steps 0..%d rms to train action: orig %.4f  edit %.4f' % (Tm - 1, np.sqrt(((ao - act_tr[jm][:, :Tm]) ** 2).mean()), np.sqrt(((ae - act_tr[jm][:, :Tm]) ** 2).mean())))

# check 3: where do actions change? by phase, target (all 20 eps) and train (100 eps)
def stage_masks(ph):
    reach = ph[:, :, 0] | ph[:, :, 1]; grasp_any = ph[:, :, 2] | ph[:, :, 3]; both = ph[:, :, 2] & ph[:, :, 3]; lift = ph[:, :, 4]; suc = ph[:, :, 5]
    return {'approach (no reach, no grasp)': ~reach & ~grasp_any & ~lift, 'reach, no grasp': reach & ~grasp_any, 'one grasp': grasp_any & ~both & ~suc,
            'both grasp, not yet up': both & ~suc, 'pot up (success)': suc}
for name, obs, ph in (('target', obs_tg, tg['phases']), ('train', obs_tr, tr['phases'])):
    Oa = obs.reshape(-1, 119)
    d = (policy_act(We, Oa) - policy_act(W, Oa)).reshape(obs.shape[0], 500, 16)
    print(f'{name}: action change of the edit, by stage (n steps | rms all dims | mean change r0 joints 0,2 | r1 joints 0,2 | grip0, grip1 sign flips %)')
    aO_ = policy_act(W, Oa).reshape(obs.shape[0], 500, 16); aE_ = aO_ + d
    for k, m in stage_masks(ph).items():
        if m.sum() == 0: continue
        fl = (np.sign(aO_[m][:, [7, 15]]) != np.sign(aE_[m][:, [7, 15]])).mean(0) * 100
        print('   %-30s %6d | %.4f | %+.3f %+.3f | %+.3f %+.3f | %.2f %.2f' % (k, m.sum(), np.sqrt((d[m] ** 2).mean()), d[m][:, 0].mean(), d[m][:, 2].mean(), d[m][:, 8].mean(), d[m][:, 10].mean(), fl[0], fl[1]))
    per_ep = np.sqrt((d ** 2).mean((1, 2)))
    print('   per-episode rms change: min %.4f median %.4f max %.4f' % (per_ep.min(), np.median(per_ep), per_ep.max()))

os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), '/work/best_1/')
print('saved copy:', os.listdir('/work/best_1'))
open('/work/notes.md', 'a').write("""
## Run 9-14
- Strength scan on real target obs t=0: best match to train actions at s=1.0 (0.054 -> 0.031; s=2: 0.052). Kinematic check: edit moves both grip sites in -x.
- Stuck states (seeds 37,43,7): robot0 pushes down (-y,-z ~15-20 mm/step commanded) but does not move, 2.8 cm above handle0 => physically blocked.
  Seed 5: closes on nothing; seed 12: marginal grasp slips at step ~150.
- Implied target success (first-10/first-10 selection, seeds 0-43): 34/44 = 77% vs train 37/44 = 84% on same seeds.
- Hold phase in successful target eps == train twins (z 1.019 vs 1.021, return 434.4 vs 434.8) => noise benign.
- Alternatives (synthetic target obs from train states; mean|err| bias-only / rms bias+noise): orig 0.038/0.068; A b0 s=1 0.000/0.036 (noise floor 0.036);
  A s=0.5 0.019/0.046; B b2 offset 0.015/0.043; C b1 offset 0.010/0.039; top-10 units 0.029/0.058. Train-env rms change of A: 0.061.
- Refined bias (quat-untouched window, n=552): (0.00989, -0.00003, -0.00008), se 0.00012; noise std 0.0029.
- Pre-contact aim displacement target-train: x -2.2 mm (t=10) -> -6.3 mm (t=22), y,z ~0, both robots.
- SAVED (run 14): b0 -= W0[:, [0,7,10,13,16]] @ (0.00989/std). Copy in /work/best_1. Only b0 changed.
""")
```