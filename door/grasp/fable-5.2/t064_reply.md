HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The along-handle probe confirms the liability. With open fingers the policy has a restoring servo along the handle (command about +8 at -6 mm rising to +25 at -36 mm, zero near +10 to +15 mm), but it is slow: roughly 8% of the error per step after the 15% tracking factor. With a closed or stuck reading the command is -23 to -33 mm/step, so a jam response lasting 4-8 steps would carry the gripper about 6-20 mm toward the handle base, and the return to contact depth takes only 3-5 steps, too few for the servo to bring it back above about -8 mm. So the closed-gripper response, at any strength, risks converting a finger jam into the blocked-short failure. I need a response that still unloads the push and moves sideways toward centre but does not drift along the handle. One principled way is to combine two of the network's own reactions: "gripper reads closed" plus "handle reads further toward the base", whose servo reaction is to move away from the base. To see whether that is feasible I will measure how the commands react to shifting each position input separately (handle-to-gripper vector, handle position, gripper position, door-to-gripper vector) along each gripper axis. A clean, sizeable along-handle reaction to one input would make the combined response practical; a weak or entangled one would rule it out.

```python
def shift_obs(S, which, d_local):
    # shift selected position inputs of states S (n,64) by a displacement given in the gripper frame (m); no change to joints
    S2 = S.copy()
    for i in range(len(S)):
        R = quat_to_R(S[i, SLQ]); dw = R @ d_local
        if 'h2e' in which: S2[i, 10:13] += dw
        if 'hpos' in which: S2[i, 3:6] += dw
        if 'd2e' in which: S2[i, 7:10] += dw
        if 'dpos' in which: S2[i, 0:3] += dw
        if 'eef' in which: S2[i, 49:52] -= dw
    return S2
# state sets: lag states (edit active) and normal entry states with open fingers
lagS = np.concatenate([Otg[e][det_tg[e] > 0.5][:40] for e in [5, 6, 7, 9, 14, 16]])
t_ = np.arange(500)[None, :].repeat(20, 0)
normS = Otg[(t_ >= 45) & (t_ < 60) & (Otg[:, :, 60] > 0.03) & (Otg[:, :, 13] < 0.1) & (-(Otg[:, :, 60] + Otg[:, :, 61]) < 0.002)]
print('lag states', lagS.shape, 'normal open entry states', normS.shape)
for nm_, S, Wd in [('LAG states, 4cm edit', lagS, Wnew), ('NORMAL open entry states, edit', normS, Wnew)]:
    base = local_disp(a_out(Wd, S)).mean(0)
    print('\n%s: base cmd [x y z] = %s' % (nm_, base.round(1)))
    print('   change of cmd [dx dy dz] for a +10 mm shift of the handle reading along gripper x | y | z')
    for which in [('h2e',), ('hpos',), ('h2e', 'hpos'), ('eef',), ('h2e', 'eef'), ('d2e',), ('h2e', 'hpos', 'd2e', 'dpos')]:
        row = '   %-22s' % '+'.join(which)
        for ax in range(3):
            d_ = np.zeros(3); d_[ax] = 0.01
            c = local_disp(a_out(Wd, shift_obs(S, which, d_))).mean(0) - base
            row += ' [%+5.1f %+5.1f %+5.1f] |' % tuple(c)
        print(row)
# dose response for the cleanest candidate along z (negative shift = handle reads further toward the base)
print('\ndose response, LAG states with 4cm edit: shift h2e (and h2e+hpos) along -z by delta')
for which in [('h2e',), ('h2e', 'hpos'), ('h2e', 'eef')]:
    for dl in [0.0, 0.01, 0.02, 0.03, 0.05]:
        c = local_disp(a_out(Wnew, shift_obs(lagS, which, np.array([0, 0, -dl])))).mean(0)
        print('   %-12s delta %2.0f mm -> cmd [%+5.1f %+5.1f %+5.1f]' % ('+'.join(which), 1000 * dl, c[0], c[1], c[2]))
```