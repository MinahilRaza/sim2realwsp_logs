HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways — but the rebalancing must not disturb the gripper-closing logic, which also reads the lateral inputs.

Using the late-descent reference for the compression nearly removes the early-closing side effect (only ep 84, already a marginal collision episode in the base, keeps a positive integral) and puts the hover equilibrium back at the recorded hover position; the gate shift δ, however, also nudges a7 upward because the close decision reads the cube's lateral inputs asymmetrically. To choose the centring method (gated perceived-cube shift vs perceived-arm set-point shift) I measure how the approach-phase gripper command responds to each lateral input (g2c_y, cube moved, arm moved via eef_y/joints) in approach states near the end of the descent, where a wrong close is most harmful.

```python
Onear = Oap[tt_ap<25]   # approach states within 25 steps of onset
def a7_sens(Wd, fn, O=Onear):
    return (act_w(Wd,fn(O.copy()))[:,7] - act_w(Wd,O)[:,7]).mean()
def shift_cols(O, cols, d):
    for c in cols: O[:,c]+=d
    return O
Wld = variants['f0.5 k1.3 ref=late-desc']
for lab,Wd in [('base',Wbase),('f0.5k1.3 ld',Wld)]:
    print(lab, 'd a7 per +1cm: g2c_y %+.3f | cube moved (cube_y+g2c_y) %+.3f | eef_y alone %+.3f | arm moved (joints+eef+g2c) %+.3f | arm abs only (joints+eef, g2c fixed) %+.3f | g2c_x %+.3f | g2c_z %+.3f' % (
        a7_sens(Wd, lambda O: shift_cols(O,[8],0.01)), a7_sens(Wd, lambda O: shift_cols(O,[1,8],0.01)), a7_sens(Wd, lambda O: shift_cols(O,[46],0.01)),
        a7_sens(Wd, lambda O: move_arm(O,(0,0.01))), a7_sens(Wd, lambda O: shift_cols(move_arm(O,(0,0.01)),[8],0.01)), a7_sens(Wd, lambda O: shift_cols(O,[7],0.01)), a7_sens(Wd, lambda O: shift_cols(O,[9],0.01))))
# the gated shift as implemented: effect on a7 in near states for delta=4.4mm vs an arm set-point shift that centres equally
# arm set-point shift: perceived eef_y and joints shifted by Delta (g2c untouched); centring per unit measured with predictor
def shift_abs_lateral(Wd_in, Delta, axis=1):
    W0n=Wd_in['W0'].copy(); b0n=Wd_in['b0'].copy()
    b0n += W0n[:,45+axis]*Delta/sd[45+axis]
    dq = Jp[:,axis]*Delta
    for j in range(7):
        b0n += W0n[:,10+j]*dq[j]/sd[10+j]
        c,s_=np.cos(dq[j]),np.sin(dq[j]); wc,ws=W0n[:,17+j].copy(),W0n[:,24+j].copy()
        # exact rotation of cos/sin inputs: cos(q+d)=c cos q - s sin q ; sin(q+d)= s cos q + c sin q
        W0n[:,17+j] = wc*c + ws*s_*sd[17+j]/sd[24+j]; W0n[:,24+j] = -wc*s_*sd[24+j]/sd[17+j] + ws*c
        b0n += wc*((c-1)*mu[17+j] - s_*mu[24+j])/sd[17+j] + ws*(s_*mu[17+j] + (c-1)*mu[24+j])/sd[24+j]
    return with_edit(W0n,b0n)
fl0=lambda O: act_w(Wld,O); m_ld=np.nanmedian(Ol[:,8]-settle_dy(fl0,Ol))
for lab,Wd in [('gated delta 4.4mm', gated_cube_shift_y(Wld,0.0044)), ('arm set-point +1cm', shift_abs_lateral(Wld,0.01))]:
    f_=lambda O: act_w(Wd,O); m_=np.nanmedian(Ol[:,8]-settle_dy(f_,Ol))
    S=early_pos_integral(Wd)
    print('%-20s settle median %.4f (from %.4f) | near-onset a7 change %+.3f | early pos-a7 max %.2f eps>0.5 %d | hover vy tg %+.4f' % (lab, m_, m_ld, (act_w(Wd,Onear)[:,7]-act_w(Wld,Onear)[:,7]).mean(), S.max(), (S>0.5).sum(), vlat(act_w(Wd,O_hover_tg))[:,1].mean()))
```