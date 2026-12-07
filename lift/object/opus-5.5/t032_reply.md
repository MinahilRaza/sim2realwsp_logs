HYPOTHESIS: The target cube is larger and much heavier. While carrying, the extra weight (≈0.069 lift units) plus the wider finger reading of the bigger cube (≈0.045) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

Alternative C (an ungated input recalibration of perceived height by −1.5 cm) produces similar carry lift (+0.053 to +0.066) but has clear side effects. Approach arm actions change by 0.03-0.04 on average, and the gripper command weakens everywhere (−0.08 approach, −0.095 carry), the opposite of what a heavier cube needs. So the grasp-mode-gated anticipation (E1), which leaves the approach and gripper untouched, is the better mechanism. Remaining design questions: the magnitude, and a physical sanity check of the load. Next, I will estimate the training cube's own load with a free-motion-only dynamics model, which gives the implied target/training weight ratio. I will also compute the network's own carry response to reading the fingers as if the cube were training-sized (−3.6 mm per finger, the measured half-size increase), as a candidate second component. Finally, for E1 scaled ×1, ×1.5, ×2 and E1 + finger component, I will compute the predicted equilibrium rise and side effects in the table/empty phases. A ratio of total loads of ≳2 would confirm that the target cube is denser, not just bigger, and support anticipating the measured weight.

```python
# (1) training cube load from free-only model (diag-velocity, full action coupling)
Cfree=fit_diag(Xf_t,Yf_t)
for lab,X_,Y_ in [('train carry',Xa_t,Ya_t),('target carry',Xa_g,Ya_g),('train free',Xf_t,Yf_t)]:
    r=(Y_-X_@Cfree).mean(0); da_=np.linalg.solve(Cfree[:7].T,-r); print(f'{lab:13s} load-equiv action {da_.round(3)} lift {Jz@da_:.4f}')
# (2) finger-size component: network's own carry response to fingers read 3.6mm closer (target carry states)
dl=0.0036
af=(policy_act(W0o,shift_fingers(Og_c,dl))-policy_act(W0o,Og_c))[:,:7].mean(0)
print('finger-size component', af.round(4), 'lift', af@Jz)
# (3) predicted rise for variants (raise_states method on target carry)
def predicted_rise(Wn,O):
    L0=lift(policy_act(W0o,O)).mean()
    dzs=np.linspace(-0.005,0.03,36)
    Le=np.array([lift(policy_act(Wn,raise_states(O,d))).mean() for d in dzs])
    return np.interp(-L0,-Le,dzs)
variants={'E1x1':dA,'E1x1.5':1.5*dA,'E1x2':2*dA,'E1+finger':dA+af}
for nm,vec in variants.items():
    Wn=make_E1(vec); pe=phase_eval(Wn,nm)
    print(nm,'vec',vec.round(3),'lift %.3f'%(vec@Jz),' predicted rise target %.2f cm'%(predicted_rise(Wn,Og2)*100),' train %.2f cm'%(predicted_rise(Wn,Ot2)*100))
    print(pe[pe.phase.isin(['appr_near','table','empty'])][['env','phase','mean_abs_arm','dlift']].round(4).to_string(index=False))
```