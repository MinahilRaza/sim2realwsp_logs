HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). They get displaced asymmetrically by contact: blocked by the lever during the approach, levered open by the handle while holding. The policy reads the gripper only through finger 2, so in the target it misjudges the gripper in both phases: it pushes in against a blocked finger (the approach jam) and pulls less when finger 2 reads "closed" (a weaker hold, as in episode 1).

The hold-phase counterfactual supports the global input fix. Giving the target's hold states training-typical finger readings raises the policy's pulling effort from 33.7 to 36.4–38.0 mm (training 39.2), so most of the target's pull deficit comes from the misread finger 2. In failed episode 1 the original policy pulled with only 23.2 mm of effort (32.7 in the training twin); reading both fingers raises it to 39.2 (α = 0.5) or 48.4 (α = 1). So the substitution's later-phase effect is in the corrective direction rather than a harmful side effect. Before committing I'll check three things. (1) Finger 1 must be the door-side finger in every recorded approach (handle at local y > 0); this is what makes reading it physically justified across door placements and rotations. (2) In the target, the approach-phase changes should concentrate in the jam episodes. (3) I'll test whether applying the same substitution to the finger-velocity inputs, the coherent "read the gripper through both fingers" version, changes anything materially.

```python
ly_app=[]
for nm,Ob,ph in [('train',O,ph_tr),('target',Ot,ph_tg)]:
    vals=[]
    for e in range(Ob.shape[0]):
        ts=[t for t in range(20,120) if ph[e,t]==0 and np.linalg.norm(Ob[e,t,h2e])<0.06]
        if ts: vals.append(np.mean([to_local(Ob,e,t)[0][1] for t in ts]))
    vals=np.array(vals); print(nm,'mean local-y of handle during close approach: min',vals.min().round(3),'median',np.median(vals).round(3), ' frac>0', (vals>0).mean())
def obs_alpha_v(Ob, alpha):
    s=obs_alpha(Ob,alpha); s[...,63]=(1-alpha)*Ob[...,63]-alpha*Ob[...,62]; return s
for al in [0.5,1.0]:
    per=[]
    for e in range(20):
        m=ph_tg[e]==0; S=Ot[e][m]
        per.append(np.abs(act(obs_alpha(S,al))[:,:7]-act(S)[:,:7]).mean())
    print(f'alpha {al} target approach |da| per ep:', np.round(per,3))
    for nm,Ob,ph in [('train',O,ph_tr),('target',Ot,ph_tg)]:
        X=Ob.reshape(-1,64); p=ph.reshape(-1)
        d=np.abs(act(obs_alpha_v(X,al))-act(obs_alpha(X,al)))
        print(f'   {nm} pos+vel vs pos-only |da| by phase:', [round(d[p==k,:7].mean(),4) for k in range(4)], ' a7 sign agree', [round((np.sign(act(obs_alpha_v(X[p==k],al))[:,7])==np.sign(act(obs_alpha(X[p==k],al))[:,7])).mean(),3) for k in range(4)])
```