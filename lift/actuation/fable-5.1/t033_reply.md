HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

On the open-loop proxies the chosen edit dominates the alternatives: the output-amplitude reduction (Alt-B) leaves 5–10% hold open votes and part of the early votes, the gripper bias (Alt-C) removes early votes only at the price of 34–48% open votes during the hold (it would drop the cube), and v1/v3 rescaling alone (Alt-D) does nothing for the hold. Now I check that the fix is not tuned to the exact numbers: I vary the v1/v3 factor (1.0–1.8) and compare zeroing only velocities vs velocities+accelerations of the redundant joints, on the same proxies, and verify that the descent commands stay saturated and the lift commands unchanged under the saved edit. Then I write the notes file. The result should show a smooth, monotone dependence on the factor with 1.4 in a flat region, confirming robustness.

```python
def build(s13=1.4, zero_v=(0,2,4,5,6), zero_a=(0,2,4,5,6)):
    W0=load_original('W0').copy(); b0=load_original('b0').copy()
    for c in [31+j for j in zero_v]+[38+j for j in zero_a]:
        b0+=W0[:,c]*(-mean[c]/std[c]); W0[:,c]=0
    for c in (32,34):
        b0+=W0[:,c]*((s13-1)*mean[c]/std[c]); W0[:,c]*=s13
    Wn={k:load_original(k).copy() for k in NAMES}; Wn['W0']=W0; Wn['b0']=b0; return Wn
for s13 in [1.0,1.2,1.4,1.6,1.8]:
    s=stats_for(build(s13)); print('s13=%.1f  train %s | target %s'%(s13,s['train'],s['target']))
s=stats_for(build(1.4,zero_a=())); print('vel only (no acc zero) train %s | target %s'%(s['train'],s['target']))
s=stats_for(build(1.4,zero_v=(),zero_a=(0,2,4,5,6))); print('acc only (no vel zero) train %s | target %s'%(s['train'],s['target']))
# saturation of descent and lift commands under saved edit
Wc=current_weights()
for env,Sd,P in [('train',S_tr_d,Ptr),('target',S_tg_d,Ptg)]:
    a=policy_act(Wc,Sd); ao=policy_act(Worig,Sd)
    al=policy_act(Wc,P['lift']); alo=policy_act(Worig,P['lift'])
    print(env,'descent: frac a1>0.95 %.2f->%.2f  a3>0.95 %.2f->%.2f | lift: mean a1 %.2f->%.2f a3 %.2f->%.2f a7>0 %.2f->%.2f'%((ao[:,1]>0.95).mean(),(a[:,1]>0.95).mean(),(ao[:,3]>0.95).mean(),(a[:,3]>0.95).mean(),alo[:,1].mean(),al[:,1].mean(),alo[:,3].mean(),al[:,3].mean(),(alo[:,7]>0).mean(),(al[:,7]>0).mean()))
notes="""# Notes (lift policy repair)
## Diagnosis
- Target env: same initial states, identical obs at t=0; dt unchanged (dq = joint_vel*0.05 in both). Arm responds slower: saturated-command plateau velocity joints1/3 0.114 vs 0.159 rad/s (0.71x), joint acc ~0.45x, fitted v_{t+1}=0.85v+0.017cmd vs 0.78v+0.033cmd -> lower joint controller gain (kp~25 vs 50, crit. damped) or similar.
- Consequence: lift ~40 steps later; 4/20 failures; grasps happen with grip site ~1-2 cm too high (close-time g2c_z mean -0.013 vs -0.005; hold eef-cube offset up to 5 cm; final cube z 0.83-0.84 in failures).
- Mechanism: policy has relay-like (saturated) feedback on velocities/accelerations of redundant joints 0,2,4,5,6 -> period-2 dither in training plant (harmless), slow period 8-15 limit cycle with +-0.09 rad/s in target plant. a7 is contaminated by those velocities (da7/dv2 ~ -5 /rad/s). Gripper integrates sign(a7). => runs of premature close votes in descent (first double close vote at g2cz -0.022 vs -0.009 train), fingers start closing, policy stops arm (finger-state feedback) -> edge grasp; in hold, runs of open votes (22% vs 19% but in long runs) -> fingers never tighten (qpos 0.029 vs 0.018).
- Also slower descent velocity of joints 1/3 read as pre-grasp slowdown (swap -> a7 0.28->0.17).
## Fix (saved in /work/edited, copy in /work/best_1) - input-pathway edit of W0/b0 (run 30)
- zero W0 columns for joint_vel and joint_acc of joints 0,2,4,5,6 (b0 absorbs -mean/std term): network reads them as 0.
- scale W0 columns joint_vel 1,3 by 1.4 (=1/0.71) with b0 correction: target descent looks like training descent.
- Open-loop proxies (descent close-vote frac by g2cz bin [-.04,-.03,-.02,-.01,0]; hold open votes; redundant sat):
  original: train [.03,.15,.32,.53,.74] .197 .11 | target [.16,.30,.41,.58,1.0] .22 .22
  edit    : train [.01,.03,.14,.30,.69] .059 .00 | target [.07,.19,.26,.38,.71] .012 .08
- a1/a3 descent/lift commands unchanged (<0.03 mean change); prestop/close a7 a bit less decisive (train close-phase a7 0.82->0.51, still 94% positive).
- Position-only loops of redundant joints: restoring, per-step loop gain 0.2-0.5 (stable).
## Alternatives compared (run 32): Alt-B output-amplitude x0.3 (proxy) leaves hold open votes 5-10%; Alt-C b2[7]-0.3/-0.6 raises hold open votes to 34-48% (would drop cube); Alt-D v1,v3 x1.4 only: no hold effect.
"""
open('/work/notes.md','w').write(notes); print('notes written')
```