HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height; in addition the policy's sideways alignment settles with the grip site offset from the cube by about 0.4 cm plus 0.35 times the cube's y position, so a finger lands on the top of cubes on the +y side, a weakness that exists in training too and that the larger cube makes more frequent and harder to recover from.

The collision table shows the sideways problem is a pre-existing habit of the policy, not something new in the target. In training 10 of 100 episodes have a finger landing on the cube, all but one with a sideways offset of at least 1.2 cm, and three of those ten end as failures. In the target all four episodes with an offset above 1.4 cm collide, recovery takes longer (first lift at 148, 162 and 290 steps) and one never recovers. The offset follows the same line in both environments (0.35 times cube y plus 0.34-0.48 cm), so about one target episode in five is exposed, and it costs roughly 5 percentage points. A correction would have to change what the policy perceives as the sideways error, and that perception continues into the closing and carrying phases, where in training the cube is always centred between the fingers. Whether an input-side correction is safe therefore depends on how the policy reacts to a perceived sideways offset while closing and holding. I will measure that now with forward passes: the distribution of the gripper-to-cube y reading during training holds, and the effect of adding 1-2 cm to that reading on the gripper command, the lift command during lift-off, and the predicted hold posture. If the gripper command or the lift-off reacts strongly, an input-side sideways correction is too risky and I will leave the approach alone.

```python
print('g2c_y during carry (train): percentiles 1,5,50,95,99:', np.percentile(tr['obs'][ph_tr[3]][:, 8], [1, 5, 50, 95, 99]).round(4))
print('g2c_y during carry (target): percentiles 1,5,50,95,99:', np.percentile(tg['obs'][ph_tg[3]][:, 8], [1, 5, 50, 95, 99]).round(4))
print('g2c_x during carry (train): percentiles 1,5,50,95,99:', np.percentile(tr['obs'][ph_tr[3]][:, 7], [1, 5, 50, 95, 99]).round(4))

# (1) hold: effect of a perceived sideways offset
print('\nHOLD states: add offset to g2c_y reading')
for nm, S, Kinv in [('train', obs_h_tr, Kinv_tr), ('target', obs_h_tg, Kinv_tg)]:
    a0 = np.clip(policy_forward(W, S)[-1], -1, 1)
    for d in [-0.010, 0.006, 0.010, 0.020]:
        o = S.copy(); o[:, 8] += d
        a1 = np.clip(policy_forward(W, o)[-1], -1, 1)
        dq = Kinv @ (a1[:, :7].mean(0) - a0[:, :7].mean(0))
        print('  %-6s offset %+.3f: a7 mean %.3f -> %.3f, frac a7<0 %.3f -> %.3f | predicted posture shift (x,y,z) mm %s | unit125 mean %.3f -> %.3f' % (
            nm, d, a0[:, 7].mean(), a1[:, 7].mean(), (a0[:, 7] < 0).mean(), (a1[:, 7] < 0).mean(), (Jp @ dq * 1000).round(1),
            policy_forward(W, S)[4][:, 125].mean(), policy_forward(W, o)[4][:, 125].mean()))

# (2) closing -> lift-off states: from first close to first lift, clean (no collision) successful episodes
def liftoff_states(o, a, cl, ct):
    S = []
    for e in range(o.shape[0]):
        if cl.kind[e] != 'success' or ct.coll[e] == 1 or cl.first_lift[e] > 125: continue
        S.append(o[e, int(cl.t_close[e]):int(cl.first_lift[e]) + 1])
    return np.concatenate(S, 0)
S_lo_tr = liftoff_states(tr['obs'], tr['actions'], cl_tr, ct_tr); S_lo_tg = liftoff_states(tg['obs'], tg['actions'], cl_tg, ct_tg)
print('\nCLOSING -> LIFT-OFF states (first close .. first lift): train n=%d, target n=%d' % (len(S_lo_tr), len(S_lo_tg)))
for nm, S in [('train', S_lo_tr), ('target', S_lo_tg)]:
    a0 = np.clip(policy_forward(W, S)[-1], -1, 1)
    print('  %-6s baseline: a7 mean %.3f frac a7<0 %.3f | lift cmd mean %.3f | g2c_y mean %.4f sd %.4f' % (nm, a0[:, 7].mean(), (a0[:, 7] < 0).mean(), (a0[:, :7] @ Jz).mean(), S[:, 8].mean(), S[:, 8].std()))
    for d in [-0.010, 0.006, 0.010, 0.020]:
        o = S.copy(); o[:, 8] += d
        a1 = np.clip(policy_forward(W, o)[-1], -1, 1)
        print('     offset %+.3f: a7 mean %.3f frac a7<0 %.3f | lift cmd mean %.3f | mean|d arm| %.3f | lateral cmd change %+.3f' % (d, a1[:, 7].mean(), (a1[:, 7] < 0).mean(), (a1[:, :7] @ Jz).mean(), np.abs(a1 - a0)[:, :7].mean(), ((a1 - a0)[:, :7] @ Jp[1]).mean()))
```