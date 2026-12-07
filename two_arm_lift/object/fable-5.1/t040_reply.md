HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that leaves the lateral servo only ~12 steps before the fingertips reach rim level in the target, so the gripper lands on the loop/rim 4-8 cm inside the bar and wedges.

The phase-gated reduction of the shoulder command does delay the descent (at α=2 most training approaches no longer reach bar+20 mm within 50 steps), but the lateral offsets at the crossing do not shrink (43 mm) and alignment is not reached: holding the arm up does not by itself make the lateral servo converge, which suggests the outward motion itself relies on the shoulder swing or that the policy's lateral commands stall when the arm is kept high. I will trace a surrogate trajectory with the gate (target seed 0, α=2) step by step — eef offsets in the handle frame, the intended Cartesian motion, and the joint actions — and compare with the ungated surrogate and the recorded training approach, to see whether the lateral command is still present and which joints it uses. If the lateral intent is present but the joints are speed-limited, a combined edit (gate + larger lateral gain) is the next test; if the lateral intent vanishes when the arm stays high, the gate idea must be dropped.

```python
Wg2 = gate_weights(2.0)
k=0; o0=O_tg[k,0].astype(np.float64)
Os_g, As_g = surrogate_rollout(Wg2, o0, T=50); Os_o, As_o = surrogate_rollout(Wd, o0, T=50)
print('target seed 0 surrogate: gated (alpha=2) vs original; rel (in,along,up) mm, intended motion mm/step, actions arm0')
for t in range(0,50,4):
    Rg=rel_in_handle_frame(Os_g[t],0); Ro=rel_in_handle_frame(Os_o[t],0)
    ig=intended_motion(Os_g[t],As_g[t],0); io=intended_motion(Os_o[t],As_o[t],0)
    print(f't={t:2d} GATED rel {np.round(Rg*1000,0)} intend {np.round(ig*1000,1)} a0 {np.round(As_g[t,:7],2)} | ORIG rel {np.round(Ro*1000,0)} intend {np.round(io*1000,1)}')
```