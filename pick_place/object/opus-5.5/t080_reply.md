HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The weight edit reproduces the implementable remap exactly (max deviation 0.005; clipping is irrelevant). The whole discrepancy comes from approximating the orientation-dependent milk_to_eef shift, R^T·e_z·(−1.85 cm), by a constant. Because the gripper is tilted about 25° and its tilt varies, the constant introduces gripper-frame horizontal errors of a few mm. The policy is sensitive to those (actions change by up to 0.5), probably through its horizontal-alignment computation. An exact version is not linear in the inputs, so I will compare three implementable variants in the closed-loop surrogate against the exact (non-implementable) remap:
- (i) the mean-direction shift;
- (ii) no milk_to_eef shift;
- (iii) a shift only along the gripper z axis.
I will compare good-close and above-top shares and the horizontal offset at first close. The variant closest to the exact reference without degrading horizontal alignment will be used.

```python
def surrogate_hd(Wc, tf, geom):
    if geom=='target': res=surrogate2(Wc,Oo,Oa,5,190,TOP_TG,dz_milk=-0.0185,tf=tf)
    else: res=surrogate2(Wc,Oo,Oa,5,190,TOP_TR,tf=tf)
    d=np.where(np.isnan(res[:,1]),-1,res[:,1])
    return f"good {(d>=0.015).mean():.2f} above {(d<0).mean():.2f} | hd med {np.nanmedian(res[:,2])*1000:.1f}mm p90 {np.nanpercentile(res[:,2],90)*1000:.1f}mm | depth med {np.nanmedian(res[:,1])*100:.1f}cm | step {np.nanmedian(res[:,0]):.0f}"
def remap_norel(obs): 
    o=remap_h(obs,DZH,dzm=DZM,parts=('j',)).reshape(-1,64).copy(); o[:,51]+=DZH; o[:,9]+=DZM; return o.reshape(obs.shape)
def remap_zonly(obs):
    o=remap_norel(obs).reshape(-1,64); o[:,2]+=(DZM-DZH)*EZG[2]; return o.reshape(obs.shape)
variants={'exact (reference)':lambda o:remap_h(o,DZH,dzm=DZM),'(i) mean-direction':remap_meandir,'(ii) no rel shift':remap_norel,'(iii) z-only rel':remap_zonly}
print('BASE target:',surrogate_hd(Worig,None,'target')); print('BASE train :',surrogate_hd(Worig,None,'train'))
for lab,tf in variants.items():
    print(f'{lab:20s} TARGET',surrogate_hd(W1g,tf,'target'))
    print(f'{"":20s} TRAIN ',surrogate_hd(W1g,tf,'train'))
# frame-level: action difference of each variant vs exact over all frames
for lab,tf in list(variants.items())[1:]:
    dd=np.abs(policy_act(W1g,tf(allO))-policy_act(W1g,remap_h(allO,DZH,dzm=DZM)))
    print(f'{lab:20s} vs exact: frac frames any|da|>0.05 {(dd.max(1)>0.05).mean():.3f}  mean|da| joints {dd[:,:7].mean():.4f}')
```