HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

In the stall the arm is not perfectly still: joints 0, 2, 4, 6 wiggle at ~0.04 rad/s while the hand stays put, and the fixed-Jz vertical-velocity estimate then scatters by ±0.4 mm/step, so the ±0.3 mm/step window loses 28% of arm0's stall states. I now widen the stationarity window (±0.6 and ±0.9 mm/step) and check the trade-off: coverage of stall states for both arms versus gate activity in the training approach/grasp states (free descents run at −2.3 mm/step median, so a ±0.6 window should still exclude them), then re-save the better setting as candidate 2.

```python
for vt in [0.006,0.012,0.018]:
    Wt=build_float(d0,d1,vthr=vt); onm,res=net_stall(Wt)
    _,_,_,_,h1t,out_t=policy_forward(Wt,Otr); a_n=np.clip(out_t,-1,1); da=np.abs(a_n-a_o).mean(1); gon=(h1t[:,G0]>0)|(h1t[:,G1]>0); gon_e=gon.reshape(100,500)
    cov=[onm[which_s==w].mean() for w in [0,1]]
    print(f'vthr={vt*50:.1f} mm/step: stall coverage arm0 {cov[0]:.2f} arm1 {cov[1]:.2f}; train gate-on approach {gon[appr].mean():.3f} grasping {gon[grasping].mean():.3f} holding {gon[holding].mean():.4f}; succ eps mean on-steps {gon_e[succ_tr].sum(1).mean():.1f}, fail {gon_e[~succ_tr].sum(1).mean():.1f}; net up gate-on arm0 {res[onm&(which_s==0),2].mean():.1f} arm1 {res[onm&(which_s==1),2].mean():.1f}')
```