HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

The family with wob gain 0.40, j1/j3 gain 0.85 and 0.0453 s lead keeps the path shape (4 steps before the trigger vz −2.48 and vx 1.15, versus −2.51 and 1.24 originally). It is stable at delays 1, 2 and 3 in every phase (hold 0.954, d3 0.993, all sampled states below 1.03). The a7 trigger statistics are nearly unchanged. Before saving I test what has not been covered: the grasp and lift phases, the large-amplitude regime (averaged gain on recorded wobbling target states, where the wobble must decay), and the gripper command on recorded target hold states. The comparison is against gain-only and lead/cut-only alternatives. The edit passes if it is below 1 in all of these.

```python
PH2=dict(grasp_free=(trs[::3,86:98:4].reshape(-1,60),False),lift_held=(trs[::3][:,98:114:5].reshape(-1,60),True),
  tgt_wobble_reach=(T[:,20:70:6].reshape(-1,60),False),tgt_wobble_hold=(T[:,110:480:18][T[:,110:480:18,2]>.835],True),
  train_chatter_hold=(tr['obs'][::4,150:400:60].reshape(-1,60),True), tgt_fail_table=(tas[:,200:480:25][tas[:,200:480:25,2]<.83],False))
M1=fam[(.4,.85,.0453)]
CAND={'orig':weights,'M1 lead+cut+gains(.4,.85)':M1,'gain-only (.4,.85)':scale_rows(weights,gv_(.4,.85,.85)),'gain-only (.3,.6)':scale_rows(weights,gv_(.3,.6,.6)),'lead+cut only':apply_lead(weights,P_cut)}
for nm,(o,h) in PH2.items():
    for cn,Wc in CAND.items():
        K=[k.mean(0)[:7] for k in gains(Wc,o,h)]
        print('%-18s %-28s'%(nm,cn),' '.join('d%d %.3f/T%.1f'%(d,*osc_max(K,RG,d)) for d in (1,2,3)),'| train d0 %.3f/T%.1f'%osc_max(K,RT,0),'| real max %.3f'%np.abs(closed_eigs(*K,RG,2)).max())
print('a7 < 0 fraction on recorded target hold states (and after-edit)')
ho=T[:,100:490][T[:,100:490,2]>.84]; hs=tas[:,100:490][tas[:,100:490,2]>.84]; ht=tr['obs'][:,100:490:3][tr['obs'][:,100:490:3,2]>.84]
for cn,Wc in CAND.items(): print('  %-28s'%cn,'raw %.3f smoothed %.3f train %.3f'%tuple((raw(Wc,x)[:,7]<0).mean() for x in (ho,hs,ht)), 'arm |a| rms on target hold',np.sqrt((np.clip(raw(Wc,ho)[:,:7],-1,1)**2).mean(0)))
```