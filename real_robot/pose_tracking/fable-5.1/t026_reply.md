HYPOTHESIS: the 4.6 Hz limit cycle is a velocity-feedback instability — the policy's oscillating arm commands are ~90% explained by its response to joint velocities (all 6 frames) and fingertip velocity, with positions/errors contributing nothing, and the SDK follower's extra phase lag at 4–5 Hz turns this learned "damping" into regenerative feedback

The linear decomposition (R² 0.95–1.0) shows the oscillating action is driven by qd (share ≈ 0.5), tip_vel (≈ 0.3) and the action history (≈ 0.2), not by positions or err5; so the fix should act on how the network reads velocities. I now characterize this pathway in the frequency domain: the per-frame Jacobians of each arm output w.r.t. its own joint velocity and w.r.t. tip_vel over the 6 history frames, the DC gain (sum over frames) versus the gain at 4.6 Hz, and the sign of the DC gain (damping if negative). Then I compare with the same gains at training near-goal points. Confirmation: the frame-to-frame weights put most weight on the newest frames (or alternate in sign), giving a high gain at 4–5 Hz relative to DC, which a moving-average re-weighting of the frames would cut while preserving the slow damping; this would define edit candidate B versus a plain gain reduction A.

```python
qd_cols = [idx(f'hist{k}_arm_qd') for k in range(6)]; tv_cols = [idx(f'hist{k}_tip_vel') for k in range(6)]; q_cols=[idx(f'hist{k}_arm_q_rel') for k in range(6)]; e5_cols=[idx(f'hist{k}_err5') for k in range(6)]
def freq_gain(per_frame, f, dt=0.02):
    # per_frame[k] = gain of frame k (k=5 newest, delay 5-k steps); returns complex gain at frequency f
    z = np.exp(-1j*2*np.pi*f*dt)
    return sum(per_frame[k] * z**(5-k) for k in range(6))
print("Target near-goal operating points: ∂a_j/∂qd_j per frame (h0..h5), DC sum, |gain| at 4.6 Hz")
for j in range(6):
    pf = np.array([Jt[qd_cols[k][j], j] for k in range(6)])
    print(f"{J[j]}: frames {np.round(pf,3)} DC {pf.sum():+.3f} |G(4.6Hz)| {abs(freq_gain(pf,4.6)):.3f} |G(2Hz)| {abs(freq_gain(pf,2.0)):.3f}")
print("∂a_j/∂tip_vel_z per frame:")
for j in range(6):
    pf = np.array([Jt[tv_cols[k][2], j] for k in range(6)])
    print(f"{J[j]}: frames {np.round(pf,3)} DC {pf.sum():+.3f} |G(4.6)| {abs(freq_gain(pf,4.6)):.3f}")
# full 6x6 DC matrices for qd->a and q->a (position) and err5->a, tipv->a
DCqd = sum(Jt[qd_cols[k]][:6] for k in range(6)); DCq = sum(Jt[q_cols[k]][:6] for k in range(6)); DCe = sum(Jt[e5_cols[k]] for k in range(6)); DCtv = sum(Jt[tv_cols[k]] for k in range(6))
print("\nDC qd->a (rows qd_j, cols a_i):\n", np.round(DCqd,3)); print("DC q_rel->a:\n", np.round(DCq,3)); print("DC err5->a:\n", np.round(DCe,3)); print("DC tipv->a:\n", np.round(DCtv,3))
# same at TRAINING near-goal points for comparison
ptsR = np.concatenate([tr['obs'][e,150:tr['length'][e]] for e in range(1,100,4)]); ptsR = ptsR[rng.choice(len(ptsR), 400, replace=False)]
Jr = jacobian_fd(W, ptsR)
print("\nTraining near-goal: ∂a_j/∂qd_j per frame")
for j in range(6):
    pf = np.array([Jr[qd_cols[k][j], j] for k in range(6)])
    print(f"{J[j]}: frames {np.round(pf,3)} DC {pf.sum():+.3f} |G(4.6Hz)| {abs(freq_gain(pf,4.6)):.3f}")
np.savez('/work/jacobians.npz', Jt=Jt, Jr=Jr)
```