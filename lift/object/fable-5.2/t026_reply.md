HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; in addition the policy's sideways alignment leaves the grip site up to 1.6 cm short of cubes on the +y side, a weakness that exists in training too and that the larger cube makes more frequent and harder to recover from.

The sideways error is one-sided and is a deliberate equilibrium of the policy, not a slow response. The offset is about -0.5 cm to 0 for cubes on the -y side and grows to +1.4 cm for cubes 2-3 cm to the +y side, and all ten training collisions are in the two +y bins. The local sideways response is stiff on both sides (79-88 per metre against hand displacement), so the hand sits where the policy wants it. Correcting this would need either a perceived-offset change, which I showed stalls the lift once it persists into the grasp, or a constant sideways push during the reach, which at best centres an error range of 2.6 cm and would have to hold a large constant action against the policy's own stiff response in a phase I cannot check. I will not edit the approach, and I will report sideways collisions as the remaining failure. The hover fix can still be made more even across grasp types: corner-to-corner grasps hover lowest because the posture follows the finger opening. I will now trace that dependence through the second hidden layer: which units change when the finger reading widens, how much each contributes to the lift command, and how those units behave in the reach. If a few units carry it and they are saturated outside the hold, their lift contribution could be removed; if it is spread over many units, I will keep the single boost.

```python
with open('/work/notes.md', 'a') as f:
    f.write(r"""
## Runs 21-25: secondary failure (sideways alignment), NOT edited
- Fingers close along world y. Offset r_y (g2c_y just before contact) vs cube_y is one-sided: about -0.5..0 cm for cube_y<0,
  +0.3/+0.8/+1.4 cm for cube_y in [0,1)/[1,2)/[2,3) cm. Same line in both envs (slope ~0.35).
- Collision = cube displaced while grip site > 6 mm above cube top. Train 10/100 (9 of them r_y >= 1.2 cm; 3 end as failures),
  target 4/20 (all r_y >= 1.4 cm; first lifts 148,162,290,never). Costs roughly 5 points in target.
- Policy's sideways loop is stiff (d c_y/d hand_y = -79..-88 per m): the offset is its equilibrium, not slow convergence.
- Perceived g2c_y offset in closing/hold is harmful: +1 cm drops lift-off lift command 0.087->0.019 (train), 0.064->-0.008 (target),
  hold posture shifts (9,12,-5) mm. => no input-side sideways correction. Reach-only constant push could only centre a 2.6 cm range. Left alone.
""")

# finger-opening pathway through h1 in hold
def h1_of(Wd, obs):
    return policy_forward(Wd, obs)[4]
S = obs_h_tg
dfin = 0.0035
o_p = S.copy(); o_p[:, 56] += dfin; o_p[:, 57] -= dfin
o_m = S.copy(); o_m[:, 56] -= dfin; o_m[:, 57] += dfin
dh1 = (h1_of(W, o_p) - h1_of(W, o_m)).mean(0) / 2          # mean change in h1 per +3.5 mm half-opening
out_p = policy_forward(W, o_p)[-1]; out_m = policy_forward(W, o_m)[-1]
d_pre = (out_p - out_m).mean(0)[:7] / 2
print('finger half-opening +3.5 mm on target hold states: mean pre-clip arm action change', d_pre.round(4), ' lift cmd change %.4f' % (Jz @ d_pre))
contrib_lift = liftw * dh1
print('sum over units of lift contribution %.4f (pre-clip, linear readout so exact)' % contrib_lift.sum())
order = np.argsort(contrib_lift)        # most negative first (wider opening -> lower lift)
cum = np.cumsum(contrib_lift[order])
print('units needed to reach 50%% / 80%% of the negative total: %d / %d' % (np.searchsorted(-cum, 0.5 * -contrib_lift[contrib_lift < 0].sum()) + 1, np.searchsorted(-cum, 0.8 * -contrib_lift[contrib_lift < 0].sum()) + 1))
print('sum of negative contributions %.4f, sum of positive %.4f' % (contrib_lift[contrib_lift < 0].sum(), contrib_lift[contrib_lift > 0].sum()))
late_tr = ph_tr[0].copy(); late_tr[:, :15] = False
h1_reach = h1_tr[late_tr]; h1_carry = h1_tr[ph_tr[3]]; h1_carry_tg = h1_tg[ph_tg[3]]
print('\ntop 15 units carrying finger opening -> lower lift command (target hold):')
print('   u   liftw    dh1/3.5mm  contrib   | carry mean tr/tg  carry sd tr/tg | reach mean  reach sd | frac |h|>0.95 in reach')
for u in order[:15]:
    print('  %3d  %+.4f  %+.4f   %+.5f | %+.2f / %+.2f     %.2f / %.2f   | %+.2f      %.2f    | %.2f' % (u, liftw[u], dh1[u], contrib_lift[u], h1_carry[:, u].mean(), h1_carry_tg[:, u].mean(), h1_carry[:, u].std(), h1_carry_tg[:, u].std(), h1_reach[:, u].mean(), h1_reach[:, u].std(), (np.abs(h1_reach[:, u]) > 0.95).mean()))
# the same split by layer-0: which h0 units read the fingers most strongly in hold
x_h = normalize(S); pre0 = x_h @ W['W0'].T + W['b0']; h0_h = np.tanh(pre0)
sens0 = (1 - h0_h ** 2).mean(0) * (W['W0'][:, 56] / sd[56] - W['W0'][:, 57] / sd[57]) * dfin      # mean change of h0 per +3.5 mm half-opening
print('\nh0 units: number with |change| > 0.02 per 3.5 mm: %d ; top 8: %s' % ((np.abs(sens0) > 0.02).sum(), [(int(u), round(float(sens0[u]), 3)) for u in np.argsort(-np.abs(sens0))[:8]]))
```