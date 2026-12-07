HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's close commit is largely timed and tuned to the tall carton's top. It succeeds only when the slightly altered carton cues push the grip decision into a "probing" chatter that ratchets the hand down until the fingers meet the body, and fails when it commits at training timing, 2.3 cm above the short top.

The commit-state comparison is clear. Training commits happen 2.5 cm below the tall top. Target successes commit 2.8 cm below the short top, the same top-relative depth, after chatter-probing. Target failures commit 2.3 cm above the short top, less aligned horizontally (dxy 1.8 vs 0.8 cm). The policy needs to read the carton's top correctly. Because the gripper is tilted about 26°, the gripper-frame x of the carton mixes horizontal and vertical offsets. A carton seen 1.86 cm lower in the relative input (a "virtual tall carton" with the real top) therefore corrects both the depth cue and the horizontal alignment at the correct grasp depth. To judge such input remaps closed-loop, I need a better approach model. I'll clamp the finger opening at its real maximum (0.0797), then check whether the model reproduces the recorded seed-paired commit steps and heights, including the target's chatter versus no-chatter split, from step 30 with original weights. If the model's paired commit-height error is ~1 cm or less and the success/failure split is visible, I'll use it to compare fixes.

```python
GMAX=0.0797
def rollout(W, o_hist, a_hist, t0, N, shift=1, milk_pos=None, milk_quat=None, return_obs=False):
    o_t=o_hist[t0].copy(); q=o_hist[t0,14:21].copy(); qprev=o_hist[t0-1,14:21].copy()
    c=grip_integrator(a_hist[:t0,7],0.0)[-1]; g=o_hist[t0,60]-o_hist[t0,61]
    mp=o_hist[t0,7:10] if milk_pos is None else milk_pos; mq=o_hist[t0,10:14] if milk_quat is None else milk_quat
    Z=[];GO=[];AA=[];OO=[]
    for k in range(N):
        a=policy_act(W, o_t[None])[0]; AA.append(a); Z.append(o_t[51]); GO.append(g); OO.append(o_t)
        cn=np.clip(c+0.2*np.sign(a[7]),-1,1)
        gt=min(0.04*(1-(cn if shift else c)),GMAX); gn=g+kg*(gt-g)
        qn=q+CQ[:,0]*0.05*a[:7]+CQ[:,1]*(q-qprev)
        o_n=synth_obs(o_t, qn, q, qprev, o_t[35:42], gn, g, mp, mq)
        qprev,q,c,g,o_t=q,qn,cn,gn,o_n
    if return_obs: return np.array(Z),np.array(GO),np.array(AA),np.array(OO)
    return np.array(Z),np.array(GO),np.array(AA)
def n_signflips(a7): s=np.sign(a7); return int((s[1:]!=s[:-1]).sum())
def model_commit(d, i, W, t0=30, N=150):
    o=d['obs'][i]; a=d['actions'][i]
    Zr,GOr,Ar=rollout(W,o,a,t0,N); k=commit_idx(np.r_[a[:t0,7],Ar[:,7]])
    first=np.argmax((Ar[:,7]>0.3)&(np.arange(N)>0))+t0
    return k, (Zr[k-t0] if k>=t0 else np.nan), n_signflips(Ar[max(first-t0,0):max(k-t0,1),7]) if k>t0 else -1
rows=[]
for i,s in enumerate(seeds_tg):
    et=idx_tr[s]
    kr_tr=commit_idx(tr['actions'][et,:,7]); kr_tg=commit_idx(tg['actions'][i,:,7])
    m_tr=model_commit(tr,et,W_orig); m_tg=model_commit(tg,i,W_orig)
    rows.append((s, tg['success'][i], kr_tr, tr['obs'][et,kr_tr,51], m_tr[0], m_tr[1], kr_tg, tg['obs'][i,kr_tg,51], m_tg[0], m_tg[1], m_tg[2]))
rows=np.array(rows,dtype=float)
print('seed succ | TRAIN rec step z | model step z || TARGET rec step z | model step z flips')
for r in rows: print(f'{int(r[0]):3d} {int(r[1])} | {int(r[2]):3d} {r[3]:.3f} | {int(r[4]):3d} {r[5]:.3f} || {int(r[6]):3d} {r[7]:.3f} | {int(r[8]):3d} {r[9]:.3f} {int(r[10])}')
print('median |z err| train %.4f target %.4f'%(np.nanmedian(np.abs(rows[:,5]-rows[:,3])), np.nanmedian(np.abs(rows[:,9]-rows[:,7]))))
```