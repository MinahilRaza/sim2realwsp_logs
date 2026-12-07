HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's hold set point (posture-defined) is lowered by the wider/asymmetric finger readings, the bigger cube hangs ~0.5 cm lower in the fingers, and the heavier payload adds ~0.7 cm steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube due to uncorrected lateral error along the finger axis.

The decomposition shows the fingers account for +0.00029 of the command gap (≈0.5 cm of set point) while the posture/height inputs carry the steep height dependence (joints alone −0.0004, eef+cube z −0.00023 for the twin's ~1 cm higher state); the target hold posture differs from the training twin's by Δq ≈ (0.006, 0.044, −0.004, 0.060, −0.005, −0.011, 0.009) rad with the eef 0.93 cm lower and the cube hanging 0.6 cm lower relative to the grip site. Fixing the fingers alone therefore leaves ~1 cm of payload sag + cube offset, too close to the 0.84 m threshold. I will now test a complementary "anticipate the sag" edit: a consistent downward shift of the policy's perceived height — eef z, cube z and the joint angles (joint_pos bias plus an exact rotation of each joint's cos/sin input pair), with the posture direction taken from the data-estimated Jacobian pseudo-inverse and checked against the observed hover-posture difference — and measure how much it changes approach/onset actions (should be small if the approach is driven by relative inputs) versus hover commands (should raise the set point by the shift).

```python
print('J+ vertical column (rad per m):', Jp[:,2].round(2))
print('data-derived posture change per +1cm eef z (from hover diff, includes x shift):', (-dj.mean(0)/0.0093*0.01).round(3))
def perceive_lower(Wd_in, dz_shift, use_joints=True, use_eef=True, use_cube=True):
    """Fold into W0/b0: policy perceives the scene/arm shifted vertically by dz_shift (negative = lower).
    Exact for eef z, cube z (bias) and joint_pos (bias); cos/sin pairs rotated exactly."""
    W0n = Wd_in['W0'].copy(); b0n = Wd_in['b0'].copy()
    shift = np.zeros(256)
    if use_eef: shift += W0n[:,47]*(dz_shift/sd[47])
    if use_cube: shift += W0n[:,2]*(dz_shift/sd[2])
    if use_joints:
        dq = Jp[:,2]*dz_shift
        for j in range(7):
            shift += W0n[:,10+j]*(dq[j]/sd[10+j])
            # cos(q+d) = c cos q - s sin q ; sin(q+d) = s cos q + c sin q  (c=cos d, s=sin d), inputs normalised
            c, s_ = np.cos(dq[j]), np.sin(dq[j])
            wc, ws = W0n[:,17+j].copy(), W0n[:,24+j].copy()
            # pre = wc*(cos' - mu_c)/sd_c + ws*(sin' - mu_s)/sd_s ; cos' = c*cosq - s*sinq, sin' = s*cosq + c*sinq
            # cosq = sd_c*x_c + mu_c ; sinq = sd_s*x_s + mu_s
            A = np.array([[c, -s_],[s_, c]])
            # new weights on x_c, x_s
            W0n[:,17+j] = (wc/sd[17+j])*A[0,0]*sd[17+j] + (ws/sd[24+j])*A[1,0]*sd[17+j]
            W0n[:,24+j] = (wc/sd[17+j])*A[0,1]*sd[24+j] + (ws/sd[24+j])*A[1,1]*sd[24+j]
            # bias: constant terms
            const_c = A[0,0]*mu[17+j] + A[0,1]*mu[24+j] - mu[17+j]
            const_s = A[1,0]*mu[17+j] + A[1,1]*mu[24+j] - mu[24+j]
            shift += wc*const_c/sd[17+j] + ws*const_s/sd[24+j]
    b0n = b0n + shift
    out = dict(Wd_in); out['W0']=W0n; out['b0']=b0n; return out
# verify exactness: edited net on obs == original net on shifted obs
Wtest = perceive_lower(W, -0.015)
O = O_hover_tg[:200]
a_edit = act_w(Wtest, O); a_ref = act(shift_obs(O, -0.015))
print('max |a_edit - a_ref| (should be ~0):', np.abs(a_edit-a_ref).max())
for dzs_ in [-0.005,-0.01,-0.015,-0.02]:
    Wd = perceive_lower(build(1.258), dzs_)
    print('--- A+B + perceive lower by %.3f ---' % dzs_)
    for n,Oset in sets.items():
        A2 = act_w(Wd,Oset); A1 = base[n]
        print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f  a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), A1[:,7].mean(), A2[:,7].mean()))
```