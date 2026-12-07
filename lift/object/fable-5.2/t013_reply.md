HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the hover drops about 1 cm because (1) the heavier load pulls the policy's finite-gain height feedback down by about 6 mm and (2) the policy reads the wider finger opening on the larger cube and lowers its lift command by a further 3-4 mm, which leaves the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

With the phase labels fixed, several second-layer units separate carrying from reaching almost perfectly in both environments. Unit 125 sits at +0.99 (training) and +0.94 (target) while carrying and at -0.94 to -0.96 during the reach; unit 64 is its mirror image; units 191, 82, 168 and 13 are similar but noisier. In the states after first contact with the cube still on the table these units are split (mean near zero, spread 0.9), which is expected because that set mixes the closing phase with failed grasp attempts. Before I use any of them as a load signal I need to know what they actually track: finger closure, cube height, or a real "cube is in hand" state. I will print their time course around the grasp in a few normal episodes and in the failed target episode 2 (where the fingers close on nothing), and check which inputs drive unit 125 by perturbing input groups. A good gate is on when the cube is held and off when the fingers are closed on nothing.

```python
cand = [125, 64, 191, 82, 168, 13, 104, 218]
def trace(o, h1, s, label, ts):
    print(label)
    print('   t  cube_z  eef_z   |g2c|  open   lifted | ' + ' '.join('h%-4d' % u for u in cand))
    for t in ts:
        print('  %3d  %.4f %.4f %.4f %.4f   %d    | ' % (t, o[t, 2], o[t, 47], np.linalg.norm(o[t, 7:10]), o[t, 56] - o[t, 57], int(s[t])) + ' '.join('%+.2f' % h1[t, u] for u in cand))

ts3 = [60, 70, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 105, 110, 120, 150, 200, 300, 400, 499]
trace(tr['obs'][4], h1_tr[4], tr['is_success'][4], '--- TRAIN ep 4', ts3)
trace(tg['obs'][10], h1_tg[10], tg['is_success'][10], '--- TARGET ep 10 (diagonal grasp, low hover)', ts3)
trace(tg['obs'][2], h1_tg[2], tg['is_success'][2], '--- TARGET ep 2 (failed grasp, fingers close on nothing)', [60, 70, 76, 78, 80, 84, 88, 92, 96, 100, 105, 110, 120, 130, 150, 180, 220, 260, 300, 350, 400, 450, 499])

# which input groups drive unit 125 (pre-activation) in carry states: ablate each group to its training-reach mean
x_carry = normalize(tg['obs'][ph_tg[3]])
x_reach_mean = normalize(tr['obs'][ph_tr[0]]).mean(0)
def h1_unit(x, u):
    h0 = np.tanh(x @ W['W0'].T + W['b0']); pre1 = h0 @ W['W1'].T + W['b1']
    return pre1[:, u]
base = h1_unit(x_carry, 125)
print('\nunit 125 pre-activation in target carry states: mean %.2f (min %.2f)' % (base.mean(), base.min()))
for n, s in OBS_FIELDS.items():
    x2 = x_carry.copy(); x2[:, s] = x_reach_mean[s]
    print('  set %-20s to reach mean -> pre-act mean %.2f (change %+.2f)' % (n, h1_unit(x2, 125).mean(), h1_unit(x2, 125).mean() - base.mean()))
```