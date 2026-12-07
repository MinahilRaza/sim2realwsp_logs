HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

Two things need checking before I finalise. First, on the recorded target ep 2 the edited network still votes to close at g2c_z ≈ −0.027 (t≈116–118) while the fingers are open, so I attribute those specific votes (same-episode training state at the same g2c, field swaps) to see whether they come from a dither-induced state feature (wrist orientation, joint posture) or from something the edit leaves untouched. Second, the edited policy shows small nonzero signed hold-phase means (e.g. a[3] ≈ −0.08 in the target hold); I estimate the implied steady-state height shift by measuring the policy's restoring gain to a vertical displacement of the eef (shifting eef_z, g2c_z and cube_z consistently) — if the gain is tens per metre, the drift is only a few millimetres, which is acceptable.

```python
Wc=current_weights()
i=2; O=tg['obs'][i]
ts=[114,115,116,117,118,119]
print('ep2 t, g2cz, grip, a7E:', [(t, round(float(O[t,9]),3), round(float(O[t,56]),3), round(float(policy_act(Wc,O[t:t+1])[0,7]),2)) for t in ts])
Ot=tr['obs'][i][40:200]; cand=np.where(Ot[:,56]>0.035)[0]
rows=[]
for t in ts:
    j=cand[np.argmin(np.linalg.norm(Ot[cand,7:10]-O[t,7:10],axis=1))]; m=Ot[j]
    r={'t':t,'a7E':policy_act(Wc,O[t:t+1])[0,7],'a7_trmatch':policy_act(Wc,m[None])[0,7]}
    for f in fields:
        oc=O[t].copy(); oc[OBS_FIELDS[f]]=m[OBS_FIELDS[f]]; r[f[:9]]=policy_act(Wc,oc[None])[0,7]
    rows.append(r)
print(pd.DataFrame(rows).round(2).to_string())
j=cand[np.argmin(np.linalg.norm(Ot[cand,7:10]-O[116,7:10],axis=1))]
print('ep2 t=116 target vs train-matched: joint_pos diff', (O[116,10:17]-Ot[j,10:17]).round(3), ' eef_quat diff', (O[116,48:52]-Ot[j,48:52]).round(4), ' jv1,3', O[116,[32,34]].round(3), Ot[j,[32,34]].round(3))
# restoring gain to vertical displacement in hold
def zgain(O, dz=0.005):
    Op=O.copy(); Om=O.copy()
    for X,s in [(Op,1),(Om,-1)]:
        X[:,47]+=s*dz; X[:,9]-=s*dz   # eef up by dz -> g2c z (cube-eef) decreases
    ap=policy_forward(Wc,Op)[5]; am=policy_forward(Wc,Om)[5]
    return ((ap-am)/(2*dz))[:,[1,3]].mean(0)
for env,Sh in [('train',S_tr_h),('target',S_tg_h)]:
    g=zgain(Sh); a=policy_act(Wc,Sh).mean(0)
    print(env,'hold: d a1/dz %.1f d a3/dz %.1f per m ; signed mean a1 %.3f a3 %.3f -> implied dz (m) a1 %.4f a3 %.4f'%(g[0],g[1],a[1],a[3],-a[1]/g[0],-a[3]/g[1]))
```