HYPOTHESIS: The target's pot-position sensor adds a constant +0.0099 m world-x bias (plus σ≈2.9 mm white noise) to all pot-derived inputs. The policy servos onto the biased handle positions and closes about 0.8 cm off, causing missed and insecure grasps; fix A (b0 bias cancellation) removes this exactly.

Localisation shows the bias acts mainly through the x components of the two gripper-to-handle vectors (g1h1 49%, g0h0 31% of the action shift) and of pot_pos (17%); the absolute handle positions contribute about 2%. The output-side alternative, fix B (constant b2 compensation), leaves 2/3 of the error in the approach (rms 0.048 vs 0.070 uncorrected; a[10] barely improves, 0.134). The bias effect is state-dependent, so B is clearly inferior to A, which is exact. Next are two checks. (1) Over the first 25 steps, where matched target and training episodes are still in nearly the same state, does fix A remove the systematic difference between target and training actions, leaving only zero-mean noise? (2) I will build a third candidate, fix C: A plus attenuation of the noisy pot-position input pathway by a gain α about the training mean. I will measure its trade-off between lower noise-induced action jitter and distortion of the trained servo behaviour on training states. Fix C is only worth it if the noise reduction clearly exceeds the distortion it introduces.

```python
# (1) early matched-pair check
rows=[]
for t0,t1 in [(0,10),(10,20),(20,26)]:
    dO=[];dA_=[]
    for i,s in enumerate(seeds_tg):
        ot = tg['obs'][i,t0:t1]; at_tr = tr['actions'][s,t0:t1]
        dO.append(policy_act(W_orig, ot)-at_tr); dA_.append(policy_act(W_A, ot)-at_tr)
    dO=np.concatenate(dO); dA_=np.concatenate(dA_)
    print(f't {t0}-{t1}: |mean diff| orig {np.abs(dO.mean(0)).mean():.4f} fixA {np.abs(dA_.mean(0)).mean():.4f} | rms orig {rms(dO):.4f} fixA {rms(dA_):.4f}')
    print('    mean diff orig', dO.mean(0).round(3)); print('    mean diff fixA', dA_.mean(0).round(3))
# (2) fix C trade-off: scale pot-derived columns by alpha about the training mean (input-centred), on top of A
rng = np.random.default_rng(2)
Otr_s = Otr[rng.choice(len(Otr), 20000, replace=False)]
A_ref = policy_act(W_orig, Otr_s)
noise_obs = perturb(Otr_s, np.zeros(3), 0.00286, np.random.default_rng(3))
for alpha in [1.0, 0.9, 0.8, 0.7]:
    W0c = W_orig['W0'].copy(); W0c[:, POSC] *= alpha
    xm = normalize(NORM['obs_mean'][None])[0]  # zero vector, mean maps to 0
    Wc = dict(W_A); Wc['W0'] = W0c
    Wc['b0'] = W_orig['b0'] - W0c[:, xcols] @ (BIAS_X / sd[xcols])
    # deterministic distortion on bias-free train states (ideal = original)
    dist = rms(policy_act(Wc, shift_obs(Otr_s, -bvec)) - A_ref)   # obs as target would show them (bias added), noise-free
    nz = rms(policy_act(Wc, shift_obs(noise_obs, -bvec)) - policy_act(Wc, shift_obs(Otr_s,-bvec)))
    print(f'alpha {alpha}: distortion vs trained (noise-free) {dist:.4f} | noise-induced rms {nz:.4f}')
```