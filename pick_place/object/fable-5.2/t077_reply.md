HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The orientation reading is usable. The x-component of the hand quaternion stays positive in every recording, so there is no sign ambiguity. An analytic first-order expansion of the closing axis's vertical component about the mean pre-grasp orientation is accurate to 0.02 rms (0.09 at worst) on the states that matter. Multiplied by the 3.5 cm pad offset, that is under 1 mm typical and 3 mm worst case. So I can state the release physically: allow closing once the higher pad is about 0.7 cm below the estimated carton top. For an upright hand over a near carton that puts the grip site about 1.2 cm below the top, which leaves more room above the lower stop and keeps the low fingertip out of the carton's full-width body. For the rolled hand of a far carton it gives 1.8-2.1 cm, slightly deeper than the saved gate, which is the safer direction there. I will build this roll-aware variant on the same two units and compare its release heights for near and far cartons with the saved gate, check holds and arm changes, and confirm on the recordings that it still blocks every pre-contact close in the failed episodes while passing the low closes of the successful ones.

```python
def cand_R(d0=0.0015, k_r=0.035, kappa=250.0, a=1.5, c=10.0, u0=229, u1=190):
    Wn = W_copy()
    Wn['b1'] = Wn['b1'] + Wn['W1'][:, u0] * m0[u0]      # mean-ablate the two reused units
    Wn['b2'] = Wn['b2'] + Wn['W2'][:, u1] * m1[u1]
    # s = eef_z - top_z + d0 - k_r * yaxz_lin ;  top_z = Z_FLOOR + TOP_RATIO*(milk_z - Z_FLOOR) ; yaxz_lin = c0 + grad.(q - q0)
    coef = np.zeros(64); coef[51] = 1.0; coef[9] = -TOP_RATIO; coef[52:56] = -k_r*grad
    const = -Z_FLOOR*(1-TOP_RATIO) + d0 - k_r*(c0 - grad @ q0)
    Wn['W0'][u0, :] = kappa*coef*stdv
    Wn['b0'][u0] = kappa*(coef @ mean + const)
    Wn['W1'][:, u0] = 0.0; Wn['W1'][u1, :] = 0.0; Wn['W1'][u1, u0] = a; Wn['b1'][u1] = a
    Wn['W2'][:, u1] = 0.0; Wn['W2'][7, u1] = -c
    return Wn
R2 = cand_R()
def s_R(o, d0=0.0015, k_r=0.035): return o[:,51] - (Z_FLOOR + TOP_RATIO*(o[:,9]-Z_FLOOR)) + d0 - k_r*yaxz_lin(o)
chk = policy_forward(R2, S_all[::5])
print('gate unit check: max |pre0[229] - 250*s| = %.5f'%np.abs(chk[1][:,229] - 250*s_R(S_all[::5])).max())
def release_by_group(W, XB, top):
    out=[]
    for below in (0.004,0.008,0.010,0.012,0.014,0.016,0.018,0.020,0.022,0.025,0.030):
        _,_,ge,ce,_ = field_at(XB, W, top-below, 0.0, 0.85); out.append('%.1f:%.2f'%(below*100, ce))
    return ' '.join(out)
Xnear_tr = np.concatenate([tr['obs'][e][max(first_move(tr,e)-12,21):first_move(tr,e)-1].astype(np.float64) for e in range(100) if first_move(tr,e)>40 and horiz_geom(tr['obs'][e][first_move(tr,e)-1:first_move(tr,e)].astype(np.float64))[2][0]<31])
Xfar_tr = np.concatenate([tr['obs'][e][max(first_move(tr,e)-12,21):first_move(tr,e)-1].astype(np.float64) for e in range(100) if first_move(tr,e)>40 and horiz_geom(tr['obs'][e][first_move(tr,e)-1:first_move(tr,e)].astype(np.float64))[2][0]>36])
print('close fraction on open-fingered dive states vs grip-site depth below the estimated top (cm):')
for nm_,W_ in (('C3 saved',C3),('R2 roll-aware',R2)):
    print('  %-14s TARGET near:'%nm_, release_by_group(W_, Xnear, 0.0578)); print('  %-14s TARGET far :'%nm_, release_by_group(W_, Xfar, 0.0578))
    print('  %-14s TRAIN  near:'%nm_, release_by_group(W_, Xnear_tr, 0.0749)); print('  %-14s TRAIN  far :'%nm_, release_by_group(W_, Xfar_tr, 0.0749))
print('linear roll estimate in these groups: target near %.2f far %.2f | train near %.2f far %.2f'%(yaxz_lin(Xnear).mean(), yaxz_lin(Xfar).mean(), yaxz_lin(Xnear_tr).mean(), yaxz_lin(Xfar_tr).mean()))
stage_effect2(tr,'TRAIN R2',R2); stage_effect2(tg,'TARGET R2',R2)
```