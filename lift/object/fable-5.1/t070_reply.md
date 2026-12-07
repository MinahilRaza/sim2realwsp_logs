HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the same pull anchors the arm while holding, so a linear input edit can only trade tracking against hover stiffness, unless the correction is routed through hidden units that are active during the approach but saturated while holding.

The compromise candidates behave as the linear picture predicts (f=0.5, k=1.3: settle slope 0.39→0.18, hover stiffness −0.007…−0.0085/cm, joint-2 saturation 2 %), and the base's own +0.01 hover push comes from edits B and D (each ≈ +0.005). Because the lateral loop is fast (original stiffness ≈ 0.22 of the displacement per step), hover stiffness must stay clearly negative, so full tracking via linear pathways is out. Before settling for the compromise I check whether the network has its own phase representation I can use: hidden units that are strongly saturated in hover states (gain 1−h0² ≈ 0) but active in descent states, with a non-negligible downstream effect on the lateral command; adding cube-position sensitivity only to such units would correct the descent set point while leaving hover untouched. I will list such units and the lateral gain available through them.

```python
_,_,h0_d,_,h1_d,_ = policy_forward(Wbase, Od[::2]); _,_,h0_h,_,h1_h,_ = policy_forward(Wbase, np.concatenate([O_hover_tr[::3],O_hover_tg[::2]]))
g_d = (1-h0_d**2).mean(0); g_h = (1-h0_h**2).mean(0); g_h_max = (1-h0_h**2).max(0)
Wout = 0.05*(J[1,:] @ Wbase['W2'][:7,:])
dvy_dh0_d = ((1-h1_d**2)*Wout[None,:]) @ Wbase['W1']; dvy_dh0_h = ((1-h1_h**2)*Wout[None,:]) @ Wbase['W1']
sel = np.where((g_h_max < 0.08) & (g_d > 0.3))[0]
print('units saturated in ALL hover states (max 1-h0^2 < 0.08) but active in descent (mean > 0.3): n=%d' % len(sel))
print(pd.DataFrame(dict(unit=sel, gain_desc=g_d[sel].round(2), gain_hover_mean=g_h[sel].round(3), gain_hover_max=g_h_max[sel].round(3), dvy_dh0_desc=dvy_dh0_d.mean(0)[sel].round(4), h0_hover=h0_h.mean(0)[sel].round(2), sign_consistency=np.round((np.sign(dvy_dh0_d[:,sel])==np.sign(dvy_dh0_d.mean(0)[sel])).mean(0),2))).to_string(index=False))
sel2 = np.where((g_h_max < 0.2) & (g_d > 0.5))[0]; print('looser (hover max<0.2, descent>0.5): n=%d' % len(sel2), sel2)
# how much lateral gain could be obtained: sum over sel of |dvy_dh0_desc| * gain_desc (per unit pre-activation change)
print('available descent lateral gain through sel units (sum |dvy/dh0|*g): %.4f per unit of pre-activation' % (np.abs(dvy_dh0_d.mean(0)[sel])*g_d[sel]).sum())
print('for reference, needed extra pull cancellation: ~0.018 per cm of cube displacement -> pre-activation change per cm needed ~ %.2f' % (0.018/max(1e-9,(np.abs(dvy_dh0_d.mean(0)[sel])*g_d[sel]).sum())))
```