HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; the policy uses the finger opening as its cue for how complete the grasp is, so the wider opening on the larger cube puts it in a lower, further-forward holding posture (about two thirds of the 1 cm height loss), and the heavier load pulls its finite-gain height feedback down further (about one third), leaving the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The joint-space model reproduces the observed shift between training and target holds almost exactly: predicted joint changes of +0.040 rad on joint 1 and +0.056 rad on joint 3 against +0.042 and +0.057 observed, and a predicted end-effector shift of (11.4, -2.6, -8.6) mm against (11.7, -2.2, -9.3) mm observed. It also corrects my attribution. The load alone accounts for only 3.2 mm of height; most of the shift comes from the finger readings, which change the mean arm action by 0.12-0.24 on six of the seven joints. So the main internal cause is how the policy reads the gripper finger positions during the hold, and the load is the smaller part. This matters for the fix: a completed grasp on the larger cube reads 17% wider than anything the policy associates with "grasp complete". Next I will map that dependence over the whole range by sweeping the finger opening reading on recorded hold states and converting the action change into a predicted hover height with the model, and I will test how much a rescaling of the finger readings by the cube-size ratio changes actions in the reach and closing phases, where the gripper reads fully open. If the hover height varies smoothly with opening and reach actions barely change under the rescaling, an input recalibration is a viable main fix.

```python
Kinv_tr = np.linalg.inv(K_tr); Kinv_tg = np.linalg.inv(K_tg)
def predicted_shift(Wd, obs, Kinv, a_target):
    # configuration shift dq such that mean action returns to a_target: mean_act(obs) - K dq = a_target
    dq = Kinv @ (mean_act(Wd, obs)[:7] - a_target)
    return dq, Jp @ dq

# sweep finger reading on TRAIN hold states: set half-opening to a fixed value for all states (symmetric about recorded centre)
print('Hover height vs finger opening reading (train hold states, original policy, load = train):')
ctr = 0.5 * (obs_h_tr[:, 56] + obs_h_tr[:, 57])
for op in [0.020, 0.030, 0.042, 0.049, 0.055, 0.062, 0.070, 0.080]:
    o = obs_h_tr.copy(); o[:, 56] = ctr + op / 2; o[:, 57] = ctr - op / 2
    dq, dp = predicted_shift(W, o, Kinv_tr, a_eq_tr)
    print('  opening %.3f -> predicted d eef (x,y,z) mm %s' % (op, (dp * 1000).round(1)))

# candidate input recalibrations of the finger readings
sd = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
half_tr_mean = (np.median(tr['obs'][:, 20:40, 2], 1) - 0.8).mean(); half_tg_mean = (np.median(tg['obs'][:, 20:40, 2], 1) - 0.8).mean()
c_size = half_tr_mean / half_tg_mean
print('\nmean half size train %.4f target %.4f ratio %.4f' % (half_tr_mean, half_tg_mean, c_size))

def recal_scale(Wd, c):
    Wn = {k: v.copy() for k, v in Wd.items()}
    for i in (56, 57):
        Wn['b0'] = Wn['b0'] + Wn['W0'][:, i] * (c - 1) * mu[i] / sd[i]
        Wn['W0'][:, i] = Wn['W0'][:, i] * c
    return Wn
def recal_shift(Wd, d):
    Wn = {k: v.copy() for k, v in Wd.items()}
    Wn['b0'] = Wn['b0'] + Wn['W0'][:, 56] * (-d) / sd[56] + Wn['W0'][:, 57] * (d) / sd[57]
    return Wn
# sanity: scaled-weights policy on obs == original policy on obs with scaled finger readings
Wc = recal_scale(W, c_size)
o_test = tg['obs'][3, 200:210].copy(); o_s = o_test.copy(); o_s[:, 56:58] *= c_size
print('sanity (max abs diff, unclipped inputs):', np.abs(policy_forward(Wc, o_test)[-1] - policy_forward(W, o_s)[-1]).max())

def phase_effect(Wn, label):
    print(label)
    for nm, o, a, ph in [('train', tr['obs'], tr['actions'], ph_tr), ('target', tg['obs'], tg['actions'], ph_tg)]:
        for pn, m in [('reach', ph[0]), ('on-table after contact', ph[1]), ('carry', ph[3])]:
            a0 = np.clip(policy_forward(W, o[m])[-1], -1, 1); a1 = np.clip(policy_forward(Wn, o[m])[-1], -1, 1)
            d = a1 - a0
            print('  %-6s %-23s n=%5d | mean|d arm| %.3f  max|mean d arm_j| %.3f | mean d a7 %+.3f  sign(a7) flips %.3f | mean d lift cmd %+.4f' % (
                nm, pn, m.sum(), np.abs(d[:, :7]).mean(), np.abs(d[:, :7].mean(0)).max(), d[:, 7].mean(), (np.sign(a1[:, 7]) != np.sign(a0[:, 7])).mean(), (d[:, :7] @ Jz).mean()))
phase_effect(recal_scale(W, c_size), '\nEdit: scale finger readings by size ratio %.3f' % c_size)
phase_effect(recal_shift(W, half_tg_mean - half_tr_mean), '\nEdit: shift finger half-opening reading by -%.4f' % (half_tg_mean - half_tr_mean))
```