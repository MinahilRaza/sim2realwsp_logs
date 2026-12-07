HYPOTHESIS: The target cube is about 3x heavier and slides 2-3x faster in the saturated grip. The policy is blind to that slip: its cube-height reading (+0.074) is cancelled by its reach-to-cube-centre pull (-0.068). Held cubes therefore sink toward 0.84 m, alongside some arm sag and diagonal-grasp slip-outs.

The counterfactual slopes confirm the blind spot quantitatively and identically in both environments. Lowering arm and cube together gives a strong restoring command, +0.58 mm/step per mm (+0.57 in target), made up of joints +0.36, eef z +0.15 and cube z +0.07. Lowering the cube within the grip gives ≈0 (+0.005 train, -0.008 target), because the cube-z pathway (+0.074) and the gripper-to-cube pathway (-0.068) cancel. To compensate slip, the hold loop would need roughly +0.5 mm/step per mm of slip, active only while a lifted cube is held, because g2c_z is also the main reach signal. I will now find which h1 units carry these slopes in held states. For each unit I will compute its sensitivity to slip, whole drop, cube z and g2c_z, weighted by its vertical-command readout, and how active and sensitive it is in the reach phase. If a few hold-specific units (e.g. the "lifted" unit h1[218] or the holding units 125/64) carry the cube-z term and are saturated or quiet during reach, a targeted rescale of their cube-z input can supply the slip gain without touching reaching.

```python
vz_unit=0.05*(Jz@load_original('W2')[:7])  # uz per unit of h1 (linear, ignoring clip)
Str=held_states(Otr,range(100),step=6)
def dh1(S,kind,dlt=0.003):
    h_up=policy_forward(Wor,perturb(S,kind,dlt))[4]; h_dn=policy_forward(Wor,perturb(S,kind,-dlt))[4]
    return (h_up-h_dn)/(2*dlt)
res={k:dh1(Str,k).mean(0)*vz_unit for k in ['slip','drop','cz','g2c']}
tot={k:v.sum() for k,v in res.items()}; print("linear sum slopes:", {k:round(v,3) for k,v in tot.items()})
# reach-phase activity
Xr=np.concatenate([Otr[i,10:85] for i in range(100)])
h1r=policy_forward(Wor,Xr)[4]; h1h=policy_forward(Wor,Str)[4]
order_=np.argsort(-np.abs(res['cz']))[:12]
print("unit  vz_unit  cz     g2c    slip   drop  | h1 hold mean/sd | h1 reach mean/sd")
for j in order_:
    print(f"{j:4d} {vz_unit[j]*1e3:+6.2f} {res['cz'][j]:+.3f} {res['g2c'][j]:+.3f} {res['slip'][j]:+.3f} {res['drop'][j]:+.3f} | {h1h[:,j].mean():+.2f} {h1h[:,j].std():.2f} | {h1r[:,j].mean():+.2f} {h1r[:,j].std():.2f}")
```