HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the policy leaves a standing fingertip offset of 0.03-0.07 m because it commands the body to close the last part of the reach and the body is frozen.

The setup is restored with the data held in memory once and the notes written, so nothing new was learned in the last run. I will now rerun the test that the crash interrupted. On recorded hold observations in both environments I replace the body entries of the action history with the nominal command (pitch 0, roll 0, full height) and measure how the commanded fingertip position moves relative to the goal. If the commanded fingertip moves toward the goal, the arm is holding back in anticipation of body motion, which would confirm the second cause and point to an edit on the body outputs or on how the arm reads them. If nothing moves, the offset comes from somewhere else, such as a weak error gain.

```python
def set_body_hist(obs_seq, body_cmd):
    o2 = np.array(obs_seq, dtype=np.float32, copy=True)
    for l in range(10):
        o2[:, 150 + 9*l + 6: 150 + 9*l + 9] = body_cmd
    return o2

def cmd_tip(Wd, obs_seq):
    a = np.clip(act_of(Wd, obs_seq)[:, :6], -1, 1)
    f1x = obs_seq[:, b5+6].astype(float) + DEFQ[6]
    return fk(np.c_[CENTER + a*HALF, f1x])[0], a

print('base obs[0:12], hold phase (last 100 steps), mean over rollouts')
for name, D, L in [('target', T, LT), ('train', R, LR)]:
    m = np.mean([D['obs'][k, min(L[k],400)-100:min(L[k],400), :12].mean(0) for k in range(len(L))], axis=0)
    s = np.mean([D['obs'][k, min(L[k],400)-100:min(L[k],400), :12].std(0) for k in range(len(L))], axis=0)
    f = np.mean([D['obs'][k, min(L[k],400)-100:min(L[k],400), b5+6].mean() for k in range(len(L))])
    print(name, 'mean', m.round(3), '\n      std ', s.round(3), ' f1x_rel', round(float(f), 4))

print('\nBody entries of action history -> nominal (0,0,+1). Open loop on recorded hold obs (last 100 steps).')
print('env  k  goal | err = goal - tip (m) | recorded body cmd in history | commanded-tip shift (m) | |goal - commanded tip| before -> after')
for name, D, L, ks in [('train', R, LR, [0, 1, 2, 3, 4, 5, 8, 9, 93]), ('target', T, LT, [0, 1, 2, 4, 5, 6])]:
    for k in ks:
        n = min(L[k], 400); seq = D['obs'][k, n-100:n]
        t0, a0 = cmd_tip(W, seq); t1, a1 = cmd_tip(W, set_body_hist(seq, (0.0, 0.0, 1.0)))
        tgt = seq[:, b5+14:b5+17].astype(float); err = seq[:, b5+17:b5+20].mean(0)/5.0
        bh = seq[:, 231+6:231+9].mean(0)
        print(f'{name:6s} {k:3d} {np.round(D["goal"][k],2)} | {np.round(err,3)} | {np.round(bh,2)} | {np.round((t1-t0).mean(0),3)} | {np.linalg.norm(tgt-t0,axis=1).mean():.3f} -> {np.linalg.norm(tgt-t1,axis=1).mean():.3f}')
```