HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls against the handle while finger 1 opens, so the policy thinks the gripper is open and jams the arm forward; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

No first-layer unit is dead, but several have very little influence: freezing unit 61 at its mean changes actions by 0.003 on average and at most 0.09 over 20,000 recorded states, so it could carry a lag signal with negligible disturbance. I now have a concrete two-part candidate. Part one is a re-weighting of how finger positions are read: move a share of the finger 1 weight onto the mirrored finger 0 input, exactly neutral for symmetric fingers, with the share chosen so the reading does not change when finger 0 yields outward and finger 1 closes by the corresponding amount (the difference between training and target holds), which gives a share of about 0.28. Part two makes the perceived opening drop when finger 0 lags finger 1 before the handle is turned. I will build part one first and test it offline: the predicted outcome is that actions on symmetric-finger states are unchanged, the commanded pull in target holds rises to the training level (about 98), and training behaviour in turn, pull and hold changes only modestly.

```python
m60, m61 = NORM['obs_mean'][60], NORM['obs_mean'][61]; s60, s61 = sd[60], sd[61]
print('finger means', m60, m61, ' sds', s60, s61)
# invariance share: hold configurations train (f0,f1) vs target
f0_tr_h, f1_tr_h = To[:,:,60][phases(To)['hold hinge>.3']].mean(), To[:,:,61][phases(To)['hold hinge>.3']].mean()
f0_tg_h, f1_tg_h = Go[:,:,60][phases(Go)['hold hinge>.3']].mean(), Go[:,:,61][phases(Go)['hold hinge>.3']].mean()
lam_inv = (f1_tg_h - f1_tr_h)/((f0_tg_h-f0_tr_h)+(f1_tg_h-f1_tr_h))
print(f'hold train (f0,f1)=({f0_tr_h:.4f},{f1_tr_h:.4f}) target ({f0_tg_h:.4f},{f1_tg_h:.4f}) -> invariant share lambda = {lam_inv:.3f}')

def reread_weights(Wd, lam):
    # reading  -f1  ->  (1-lam)*(-f1) + lam*f0 ; exact on f0 = -f1
    Wn = {k:v.copy() for k,v in Wd.items()}
    w61o = Wd['W0'][:,61]
    Wn['W0'][:,60] = Wd['W0'][:,60] - lam*w61o*(s60/s61)
    Wn['W0'][:,61] = (1-lam)*w61o
    Wn['b0'] = Wd['b0'] - lam*w61o*(m60+m61)/s61
    return Wn
LAM = 0.28
WB = reread_weights(W, LAM)
# check 1: exact on symmetric fingers
St = To.reshape(-1,64)[::7].copy(); St[:,61] = -St[:,60]
print('max |d action| on symmetric-finger states:', np.abs(a_out(WB,St)-a_out(W,St)).max())
# check 2: equivalence with observation-level counterfactual
St2 = To.reshape(-1,64)[::7]; St2c = St2.copy(); St2c[:,61] = (1-LAM)*St2[:,61] + LAM*(-St2[:,60])
print('max |weights-edit - obs-counterfactual| :', np.abs(a_out(WB,St2)-a_out(W,St2c)).max())
# check 3: per phase effects in both envs
rs = np.random.RandomState(0)
for name,O in [('train',To),('target',Go)]:
    print(name)
    for k,m in phases(O).items():
        S = O[m]
        if len(S)>5000: S = S[rs.choice(len(S),5000,replace=False)]
        b = a_out(W,S); o = a_out(WB,S)
        dd = np.abs(np.clip(o,-1,1)-np.clip(b,-1,1))
        print(f'   {k:20s} mean|d arm| {dd[:,:7].mean():.3f} | adv {1000*adv_rate(b).mean():+6.1f}->{1000*adv_rate(o).mean():+6.1f} | turn {1000*turn_rate(b).mean():+6.1f}->{1000*turn_rate(o).mean():+6.1f} | pull {1000*pull_rate(b).mean():+6.1f}->{1000*pull_rate(o).mean():+6.1f} | a7 {b[:,7].mean():+.2f}->{o[:,7].mean():+.2f} | a7 sign flips {100*np.mean(np.sign(o[:,7])!=np.sign(b[:,7])):.1f}%')
```