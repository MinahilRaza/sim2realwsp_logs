HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

Driving joint1 alone is worse than E6's Jacobian direction:
- For robot1, shoulder-back reduces the outward push in stalls (out +8.6 → -6.5 to -11 mm/step), which works against sliding off.
- For robot0 it creates upward commands in aligned states 1-2.5 cm above the handle (+1 to +9 at amplitude ≥ 1.5), the hover-trap pattern.

E6's brief extra downward push in the early approach (5-8 steps) is a smaller cost, and the modelled crossings, which include it, are no worse than the original's (Pst 0.30/0.28 vs 0.29/0.36).

So E6 becomes the submission candidate and I'll save it (backup /work/best_2). I'll also check one remaining part of the hold component: B's constant cue-gated upward drive must not lift aligned grippers off the bar just below the window (-1.5 to +1 cm, where the policy closes). The check covers the commanded vertical motion and the gripper command in those target and training states. The component is fine if aligned grippers there still descend or hold and the gripper command is unchanged.

```python
for k_ in NAMES:
    save_edit(k_, WE6[k_].astype(load_original(k_).dtype))
print('saved E6; diff', max(np.abs(current_weights()[k_]-WE6[k_]).max() for k_ in NAMES))
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited', '/work/best_2')
for env, D, dA, dB in [('TG',tg,d0t,d1t),('TR',tr,d0r,d1r)]:
    Oe_ = D['obs']; ph_e = D['phases']
    for r, d_ in ((0,dA),(1,dB)):
        hz = -Oe_[..., 15+3*r]; inward = (-d_[...,1]) if r==0 else d_[...,1]
        e_ = 2*Oe_[...,2] - (Oe_[...,9]+Oe_[...,12])/2 - 0.81
        mm = (np.abs(inward)<0.02)&(e_<0.01)&(hz>-0.015)&(hz<0.01)&~ph_e[...,2+r]
        if mm.sum()<5: print(env, r, 'n', mm.sum()); continue
        Ox = Oe_[mm]; Ox = Ox[np.random.default_rng(6).choice(len(Ox), min(100,len(Ox)), replace=False)]
        z0_ = cart_of(Ox, policy_act(orig,Ox), r)[:,2].mean()*1000; z1_ = cart_of(Ox, policy_act(WE6,Ox), r)[:,2].mean()*1000
        g0_ = policy_act(orig,Ox)[:,8*r+7].mean(); g1_ = policy_act(WE6,Ox)[:,8*r+7].mean()
        print(f'{env} r{r} aligned pre-grasp (-1.5..1cm) n {mm.sum()}: cmd z orig {z0_:+.1f} E6 {z1_:+.1f} mm/step; grip act orig {g0_:+.2f} E6 {g1_:+.2f}')
with open('/work/notes.md','a') as f_:
    f_.write("""
## Runs 107-114
- E4 coverage of r0 stuck time 56% (seed3 inside loop h-0.4 in 6cm; seeds7/9 drift to h3.7 on rim). E5 (hi 4.5cm) -> aligned h>3cm cmd z +5 (hover trap), model hover .05 -> rejected.
- E4 itself: aligned r0 at h2.5-3.5 net z +1..+5 (trap risk). E6 = soft upper edge (beta 133, centre 2.75cm): aligned bins all descend (-12,-2,-9,-17);
  stall r0 z -8.2 out +20.4, r1 +1.8/+9.2; TR gate 0.002 max; hold +2.0/+2.2cm; train |da| .027. SAVED (run 115), copy /work/best_2.
- Joint1-only drive (E7) worse: r1 loses outward push, r0 aligned trap. E6 early-approach brief extra down push (saturation) accepted (model Pst .30/.28).
- Alternatives compared: B (hold only) stall z/out r0 -20/+18; C (A+.75B) -21/+21, hold +2.4; F (A+band) hold only +0.9/+1.3.
""")
```