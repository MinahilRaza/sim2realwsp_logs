HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy uses robot0's finger velocity in two ways:
- as a state-like "gripper busy, hold the arm" gate during closing, which the slower fingers under-drive, so robot0 lifts before clamping;
- as an integrating drive on robot0's joint 3 during opening, which the slower fingers already reproduce correctly, because the total opening is unchanged.

The joint-drift check exposed a real flaw in A. Robot0's joint-3 position at step 20 in the recorded target episodes matches training to within 0.003 rad (std 0.004). So the original policy already produces the training trajectory during the slow opening: its joint-3 response integrates finger velocity, and the integral (the opening distance) is the same in both environments. A multiplies that integral by 1.8. Open loop, it shifts robot0's commanded joint-3 motion by about -0.19 rad (training) and -0.25 rad (target) over the first 25 steps, against a natural spread of 0.03 rad. So the plain column rescale is right for the closing gate but wrong for the opening pathway. A pathway-selective version would rescale the velocity weights only of first-layer units that carry the lift gate, not those that drive joint 3. To see whether the two pathways use separable units, I will patch each first-layer unit between the original and the 1.8x velocity reading in two state sets:
- late-closing states, measuring robot0's lift intent;
- target opening states (steps 3-15), measuring robot0's joint-3 command.

```python
WA_ = WA  # full A
def unit_patch_effects(S, f_out):
    _,_,h_o,_,_,_ = policy_forward(Worig, S); _,_,h_a,_,_,_ = policy_forward(WA_, S)
    base = f_out(out_from_h0(h_o))
    eff=np.zeros(256)
    for j in range(256):
        h=h_o.copy(); h[:,j]=h_a[:,j]; eff[j]=(f_out(out_from_h0(h))-base).mean()
    return eff, (f_out(out_from_h0(h_a))-base).mean()
S_open = np.concatenate([tg['obs'][i,3:15] for i in range(20)] + [tr['obs'][e,1:8] for e in range(0,100,2)])
S_open = S_open[S_open[:,67]>0.01]
eff_lift, tot_lift = unit_patch_effects(Ltg, lambda a: lift_intent(a)[0])
eff_j3, tot_j3 = unit_patch_effects(S_open, lambda a: a[:,2])
print('total A effect: late-closing dL0 %.3f (sum units %.3f) ; opening d a2 %.3f (sum units %.3f)'%(tot_lift, eff_lift.sum(), tot_j3, eff_j3.sum()))
w_eff_abs = np.abs(w_eff)
top_l = np.argsort(eff_lift)[:15]; top_j = np.argsort(-np.abs(eff_j3))[:15]
print('top lift-gating units', [(j, round(eff_lift[j],3), round(eff_j3[j],3)) for j in top_l])
print('top joint3-opening units', [(j, round(eff_lift[j],3), round(eff_j3[j],3)) for j in top_j])
print('corr of per-unit effects', np.corrcoef(eff_lift, eff_j3)[0,1].round(3))
```