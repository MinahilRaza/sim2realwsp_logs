HYPOTHESIS: the target handle has a restoring spring; the policy's elbow/shoulder drive (a[3], a[1], a[2], a[5]) during the turn is much weaker in the target because the observations it reads there (eef below/in front of the handle, lagging handle angle, altered joint configuration, closing fingers) move it out of its learned pushing regime, so the hand slides off and the handle springs back.

In matched episode 2, training saturates a[3]=+1.0 for the whole turn with a[5] at 0.5-1.0 and a[2] rising to +0.85, whereas the target gets only a[3]≈0.2-0.5, a[2]≤0.3 and a[5] lower: the policy pushes with roughly half the force. I will attribute this action gap to input fields with counterfactual forward passes: for each target step in the turn I take the training step with matched handle angle, and swap each observation field (one at a time, in both directions) to see which field explains the loss of drive in a[3]/a[1]/a[2]/a[5]. If one or two fields (e.g. handle_to_eef/door_to_eef z, gripper_qpos, or joint positions) account for most of the gap, those are the pathways to edit.

```python
fields=list(OBS_FIELDS.keys())
def swap_attrib(e, tsteps_tg, out_idx):
    res=np.zeros((len(tsteps_tg),len(fields))); base=[]
    for i,t in enumerate(tsteps_tg):
        hq=o_tg[e,t,13]; cand=np.where((o_tr[e,:,6]<0.05))[0]; tt=cand[np.argmin(np.abs(o_tr[e,cand,13]-hq))]
        ob=o_tg[e,t].copy(); a0=policy_act(W,ob[None])[0,out_idx]; a_tr_m=policy_act(W,o_tr[e,tt][None])[0,out_idx]
        base.append((a0,a_tr_m))
        for j,f in enumerate(fields):
            ob2=ob.copy(); ob2[OBS_FIELDS[f]]=o_tr[e,tt,OBS_FIELDS[f]]; res[i,j]=policy_act(W,ob2[None])[0,out_idx]-a0
    return np.array(base),res
for out_idx in [3,1,2,5]:
    base,res=swap_attrib(2, list(range(60,150,5)), out_idx)
    print(f"a[{out_idx}]: target mean {base[:,0].mean():.2f}, train-matched mean {base[:,1].mean():.2f}")
    order=np.argsort(-np.abs(res.mean(0)))
    print("   mean effect of swapping field to train value:", [(fields[j], round(res.mean(0)[j],3)) for j in order[:8]])
```