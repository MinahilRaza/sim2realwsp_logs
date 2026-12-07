HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the pull also anchors the arm while holding, so the robust fix is to rebalance the two pathways — but the rebalancing must not disturb the gripper-closing logic, which also reads the lateral inputs.

The early closing comes from the absolute-pull compression (f-only already produces it in ep 84; k-only does not) and is strongest for +y cubes, where the compression toward the hover reference (y ≈ −1.5 cm) makes the arm appear to be where it normally holds the cube, which biases the gripper logic toward closing. A natural remedy is to compress about the approach/late-descent reference instead (perceived y then stays near the true value during the approach, and the frozen half of the pull acts in hover as a small −y push that happens to counter the base's +0.01 push). I will test the compression with the late-descent reference and with the approach-state mean as reference, plus milder-f/higher-k combinations, scoring early positive-a7 integrals, settle slope/mean, and hover profiles.

```python
O_ref_ap = Oap.mean(0); O_ref_ld = Ol.mean(0)
variants = {
 'f0.5 k1.3 ref=hover': M0,
 'f0.5 k1.3 ref=late-desc': gain_g2c_y(compress_abs_lateral(Wbase,0.5,O_ref=O_ref_ld),1.3),
 'f0.5 k1.3 ref=approach': gain_g2c_y(compress_abs_lateral(Wbase,0.5,O_ref=O_ref_ap),1.3),
 'f0.5 k1.0 ref=late-desc': compress_abs_lateral(Wbase,0.5,O_ref=O_ref_ld),
 'f0.7 k1.5 ref=late-desc': gain_g2c_y(compress_abs_lateral(Wbase,0.7,O_ref=O_ref_ld),1.5),
 'f0.6 k1.5 ref=late-desc': gain_g2c_y(compress_abs_lateral(Wbase,0.6,O_ref=O_ref_ld),1.5),
}
for lab,Wd in variants.items():
    S=early_pos_integral(Wd)
    A2=act_w(Wd,Oap); sat2=(np.abs(A2[:,2])>0.98).mean()
    print('%-26s early pos-a7: mean %.3f max %.3f eps>0.5 %d | j2 sat %.3f | approach a7 mean %+.3f' % (lab, S.mean(), S.max(), (S>0.5).sum(), sat2, A2[:,7].mean()))
    score_settle(Wd, '   settle')
    print('   hover profile train %s | target %s ; hover vz tr %.5f tg %.5f' % (np.round(hover_profile(Wd,O_hover_tr),4), np.round(hover_profile(Wd,O_hover_tg),4), vz(act_w(Wd,O_hover_tr)).mean(), vz(act_w(Wd,O_hover_tg)).mean()))
```