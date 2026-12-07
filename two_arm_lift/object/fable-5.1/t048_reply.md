HYPOTHESIS: The pot body is 1.2× larger so the handle loops/rim are 2.8 cm higher; the policy's descent profile is nearly open-loop in absolute height, so the fingers land on the handle loop inboard of the bar and the arm stalls in contact.

NORM is a dict with the four constants. I now run the sensitivity test: on target approach states (t=5–30, all 20 episodes, before stalling) I perturb the observation inputs (pot z, handle z, eef z, rel-up, and their training-consistent combination) and measure the change of intended eef motion (mm/step, via the Jacobian) for the arm, for δ = 1.4, 2.8, 4.2 cm. A useful lever must raise the intended vertical motion by a few mm/step (the intended downward motion in the approach is ~10–30 mm/step), consistently across episodes; if the combination acts mostly through eef_z/handle_z, that defines the bias edit.

```python
sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); mu=NORM['obs_mean']
print('std of pot z, handle0 z, handle1 z, rel0 up, rel1 up, eef0 z, eef1 z:', sd[[2,9,12,15,18,56,106]].round(4))
print('mean:', mu[[2,9,12,15,18,56,106]].round(4))
W=current_weights()
# approach states in target: t=5..30
def intended_batch(o_flat,a_flat,which):
    out=np.zeros((len(o_flat),3))
    for n in range(len(o_flat)):
        if which==0: J=jac(o_flat[n,19:26],B0,np.pi/2); out[n]=J@(0.05*a_flat[n,0:7])
        else: J=jac(o_flat[n,69:76],B1,-np.pi/2); out[n]=J@(0.05*a_flat[n,8:15])
    return out
ts=np.arange(5,31)
O=o_tg[:,ts].reshape(-1,119)
def pert(O,spec,delta):
    O2=O.copy()
    for col,sign in spec: O2[:,col]+=sign*delta
    return O2
specs={'pot z':[(2,1)],'handle z':[(9,1),(12,1)],'rel up':[(15,1),(18,1)],'eef z':[(56,1),(106,1)],
       'fiction (handle z-,eef z-,pot z-half)':None}
base_a=policy_act(W,O); base0=intended_batch(O,base_a,0); base1=intended_batch(O,base_a,1)
print('baseline mean intended (out?no: world) z-motion mm/step arm0 %.2f arm1 %.2f'%(1000*base0[:,2].mean(),1000*base1[:,2].mean()))
for name,spec in specs.items():
    for delta in [-0.028,0.028]:
        if spec is None:
            O2=O.copy(); O2[:,[9,12,56,106]]+= delta; O2[:,2]+=delta/2
        else: O2=pert(O,spec,delta)
        a2=policy_act(W,O2); i0=intended_batch(O2,a2,0); i1=intended_batch(O2,a2,1)
        print(f'{name:40s} delta={delta:+.3f}: d(z-motion) arm0 {1000*(i0[:,2]-base0[:,2]).mean():+.2f} arm1 {1000*(i1[:,2]-base1[:,2]).mean():+.2f} mm/step; |da| {np.abs(a2-base_a).mean():.3f}')
```