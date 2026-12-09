HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The one-feature-at-a-time test pins the first cause to the look-ahead in the model. With the original policy, the full robot path leaves 93-95 of 100 rollouts oscillating; removing only the 0.2 s look-ahead leaves none, and sending every step while keeping the look-ahead leaves 19 (ideal shoulder) or none (with play). Shortening the trajectory to 0.1 s brings the oscillation back even without look-ahead (25-69), so the 0.2 s trajectory acts as a smoother that the look-ahead cancels. For the saved policy, the predicted hold errors on the 20 recorded rollouts are 0.015 m for goal 1, 0.008 m for goals 2 and 3, and 0.031-0.041 m for goal 0, down from 0.072-0.078 m. Goal 0 therefore has the thinnest margin, about 1-2 cm, because it lies within a few millimetres of full arm extension. I will not add an error-gain increase to squeeze it further, since that pushed one goal to a distant hold point earlier. Next I will add unit-level evidence for both pathways: which first-layer units carry the frame-to-frame velocity differencing into the wrist roll and elbow outputs, and which carry the body pitch reading into the arm outputs, and how concentrated each is.

```python
def downstream_gain(Wd, x0, eps=1e-4):
    """d(output)/d(first-layer pre-activation) at x0, by finite differences on the layer-0 pre-activations."""
    pre0 = Wd['W0'] @ x0 + Wd['b0']
    def rest(P):
        h = np.where(P > 0, P, np.exp(np.minimum(P, 0)) - 1)
        for i in (1, 2):
            z = h @ Wd[f'W{i}'].T + Wd[f'b{i}']; h = np.where(z > 0, z, np.exp(np.minimum(z, 0)) - 1)
        return h @ Wd['W3'].T + Wd['b3']
    P = np.tile(pre0, (1024, 1)); idx = np.arange(512); P[idx, idx] += eps; P[512 + idx, idx] -= eps
    Y = rest(P); return ((Y[:512] - Y[512:])/(2*eps)).T, pre0          # [9, 512]

k = 1; H = HOLD[k]; q, a, e, res = fixed_point(Wn, H['tgt'], H['q'], H['a'], f1x=H['f1x']); x0 = static_obs(q, H['tgt'], a, H['f1x'])
G, pre0 = downstream_gain(Wn, x0); W0o = Wn['W0']
print(f'hold point goal 1: first-layer units active (pre>0): {(pre0 > 0).sum()} of 512')
def unit_contrib(out_row, cols):
    """Per unit: gain from each input column to the chosen output through that unit (action units)."""
    return G[out_row][:, None]*W0o[:, cols]            # [512, len(cols)]
for (row, off, lab) in [(5, 7 + 5, 'wr1 output <- wr1 velocity'), (2, 22, 'el0 output <- tip velocity z'), (5, 21, 'wr1 output <- tip velocity y')]:
    cols = [12 + 23*h + off for h in range(6)]; C = unit_contrib(row, cols)           # [512, 6 frames]
    total = C.sum(0); mean_part = C.mean(1, keepdims=True); diff_part = C - mean_part      # per unit: steady part and frame-differencing part
    strength = np.abs(diff_part).sum(1); order = np.argsort(-strength)
    cum = np.cumsum(strength[order])/strength.sum()
    print(f'{lab}: total per-frame gain {np.round(total*HALF[row], 3)} (rad per rad/s or m/s)')
    print(f'   differencing strength: top 10 units carry {cum[9]*100:.0f}%, top 30 {cum[29]*100:.0f}%, top 100 {cum[99]*100:.0f}%; top units {order[:8].tolist()}')
    # counterfactual: remove differencing only in the top-30 units (their 6 frame columns -> mean) and see the per-frame gain
    W_cf = {kk: v.copy() for kk, v in Wn.items()}; top = order[:30]
    W_cf['W0'][np.ix_(top, cols)] = W0o[np.ix_(top, cols)].mean(1, keepdims=True)
    Jcf = jac(W_cf, x0); print(f'   after averaging these columns in the top-30 units only: per-frame gain {np.round(HALF[row]*Jcf[row, cols], 3)}')

# body pitch reading -> arm outputs
Cp = G[:6][:, :, None]*np.stack([W0o[:, 9] + W0o[:, 6], W0o[:, 10] - W0o[:, 7]], 1)[None]       # [6 outputs, 512 units, (pitch, roll)]
for i, lab in enumerate(['pitch', 'roll']):
    tot = Cp[:, :, i].sum(1)*HALF; s = np.abs(Cp[:, :, i]*HALF[:, None]).sum(0); order = np.argsort(-s); cum = np.cumsum(s[order])/s.sum()
    print(f'arm joint target shift per rad of body {lab} reading (sh0..wr1): {np.round(tot, 3)}; top 10 units carry {cum[9]*100:.0f}%, top 50 {cum[49]*100:.0f}%, top 150 {cum[149]*100:.0f}%')
Jo = FP[1]['J']; print('check against direct finite difference (pitch):', np.round(HALF*(Jo[:6, 9] + Jo[:6, 6]), 3))
```