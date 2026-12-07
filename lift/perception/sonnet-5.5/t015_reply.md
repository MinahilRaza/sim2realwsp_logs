HYPOTHESIS: the +1.0 cm x-bias in the cube observations causes the failures through an off-center grasp. The 3 mm noise is minor, because it mostly perturbs joint 2 by about 0.25 rms in action, while the policy's own per-step action chatter on that joint is 1.4 rms.

The noise sensitivity is dominated by the y-axis, since the y inputs have the finest normalisation scale, with an sd of 0.0084 on g2c_y. Even there, the induced change is small next to what the policy does on its own, and the 3 mm shifts have zero mean effect. Target and train per-step action changes also look the same (target t≥200: 1.36 on joint 2, train: 1.44). I therefore won't trade away the learned fine alignment gain for noise suppression. Before finalising I'll test that the bias is a constant additive offset and not a scale error or a drifting one. I'll look at the per-episode bias against cube position, and at the reward-inversion fit in separate time windows. I'll also compare the saved input-side edit with a fundamentally different output-side alternative, a constant shift in b2, using the recovery error on bias-shifted training observations.

```python
# 1) is the bias additive-constant? per-episode static-phase bias vs cube x,y position (scale error would show a slope)
bx = dcube[:,:,0].mean(1); by = dcube[:,:,1].mean(1); bz = dcube[:,:,2].mean(1)
cx = O_tr[:20,0,0]; cy = O_tr[:20,0,1]
sl_x = stats.linregress(cx, bx); sl_y = stats.linregress(cy, by)
print('bias_x vs true cube x: slope %.4f +- %.4f, intercept %.5f' % (sl_x.slope, sl_x.stderr, sl_x.intercept))
print('bias_y vs true cube y: slope %.4f +- %.4f, intercept %.5f' % (sl_y.slope, sl_y.stderr, sl_y.intercept))
print('bias_x vs cube z-size corr:', np.corrcoef(O_tr[:20,0,2], bx)[0,1].round(2))
# 2) reward-inversion offset fit in separate time windows
for (t0,t1) in [(0,25),(25,50),(50,80)]:
    m = (R_tg<0.40)&(R_tg>0.02); m[:,:t0]=False; m[:,t1:]=False
    G = O_tg[:,:,7:10][m]; dr = d_from_reward(R_tg[m])
    if m.sum()>20:
        r_ = least_squares(lambda b: np.linalg.norm(G-b,axis=1)-dr, x0=np.zeros(3))
        print(f'window {t0}-{t1}: n={m.sum()} fitted offset (minus train geometry const [0.0015,0.0001,-0.002]):', (r_.x-np.array([0.0015,0.0001,-0.002])).round(4))
# 3) alternative B: constant output-bias patch (b2) cancelling mean action shift of the bias on training obs (phase-agnostic)
O_b = perturb(O_tr, 0.010, SIG, np.random.default_rng(1))
Wo = {k: load_original(k) for k in NAMES}
a_orig_on_b = policy_act(Wo, O_b.reshape(-1,60)).reshape(100,500,8)
shift_mean = (a_orig_on_b - a_ref).mean((0,1))
print('B: mean shift to cancel via b2:', shift_mean.round(3))
WB = dict(Wo); WB['b2'] = Wo['b2'] - shift_mean
a_B = policy_act(WB, O_b.reshape(-1,60)).reshape(100,500,8)
WA = dict(Wo); WA['b0'] = b0_new32
a_A = policy_act(WA, O_b.reshape(-1,60)).reshape(100,500,8)
O_n = perturb(O_tr, 0.0, SIG, np.random.default_rng(1))
a_noiseonly = policy_act(Wo, O_n.reshape(-1,60)).reshape(100,500,8)
for pn,sl in ph.items():
    def rep(a): 
        d=(a-a_ref)[:,sl]; return np.sqrt((d**2).mean()).round(4), np.abs(d.mean((0,1))).max().round(4)
    print(f'{pn:20s} (rms err, max|mean err|)  none {rep(a_orig_on_b)}  A(b0) {rep(a_A)}  B(b2) {rep(a_B)}  [noise-only floor {rep(a_noiseonly)}]')
```