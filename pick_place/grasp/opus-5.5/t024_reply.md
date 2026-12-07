HYPOTHESIS: The target gripper's command ramp is ~3.05x slower: free-motion finger speed is 0.0208 vs 0.0634 m/s, very consistent across episodes. The policy's velocity-based contact sensing ("descend while the fingers move, lift when they stop") therefore fires early, and it lifts before contact; the 3x longer release dead time is a secondary cause of drops outside the compartment.

The opening plateau is very tight (training 0.0587-0.0641, target 0.0207-0.0213 m/s), so the speed ratio is k = 3.05; training closing strokes are usually cut short by contact, so their ratio (2.7) underestimates it. I'll record the findings in /work/notes.md. Then I'll build fix A with k = 3.05 (scaling gripper_qvel W0 columns about the normalisation mean, with a compensating b0 shift) and measure where it changes the policy's actions on all recorded states of both environments, broken down by phase. I expect the largest changes when fingers are moving (closing before contact, opening at release and at episode start) and small changes during reach, held carry and hover. Large changes in held phases would mean the rescaling disturbs behaviour that should not change.

```python
notes = """# Notes (gripper-slowdown diagnosis)
## Findings
- Matched train/target episodes have identical obs & actions at step 0; first divergence at step 1 is ONLY gripper_qvel.
- Arm dynamics identical (FK model fit: base (-0.5,-0.1,0.912), grip site 0.2035 m along flange z, err <1 mm both envs).
- Target gripper command ramp ~3.05x slower: free finger speed plateau 0.0208 m/s (target) vs 0.0634 (train); response
  independent of |a7| (sign-based ramp) in both. Release dead time (a7->-1 until fingers open) 19-23 steps target vs 7 train.
- Failure modes (10 target failures): 8x no two-pad grasp: arm lifts/carries ~same step as in training while fingers still
  0.045-0.069 m wide -> carton dragged/tipped (seed 0 tips at step 94); dithering a7 stalls slow ramp (seed 3).
  2x (seeds 4,17) grasped & carried, release command late + 20-step dead time -> dropped at x~-0.17 outside compartment.
- Mechanism: lift switch is decided in first steps after close cmd; afterwards self-sustained via joint_vel/joint_acc.
  In training, at grasp onset+1, swapping gripper_qvel back to a closing value turns dz from +0.6 to -15 mm/step (descend),
  swapping width does ~nothing -> policy uses finger VELOCITY as contact sensor ("descend while closing, lift when stopped").
## Fix candidates
- A: scale W0 gripper_qvel columns by k=3.05 about obs mean (b0 corrected): sensor recalibration to new finger speed.
"""
os.makedirs('/work',exist_ok=True); open('/work/notes.md','w').write(notes)
K=3.05
W0A,b0A=make_qvel_scaled(K)
WA=dict(load_original_all:=None) if False else None
WA={n:load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; WA['W0']=W0A; WA['b0']=b0A
W_orig={n:load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}
def phase_label(P):
    # 0 pre-grasp, 1 grasped (not over compartment), 2 carry/over compartment, 3 placed
    lab=np.zeros(P.shape[:2],int)
    lab[P[:,:,1]]=1; lab[P[:,:,3]]=2; lab[P[:,:,4]]=3
    return lab
def change_stats(Wnew, O, P, name):
    ob=O.reshape(-1,64); a0=policy_act(W_orig,ob); a1=policy_act(Wnew,ob)
    lab=phase_label(P).ravel(); w=(ob[:,60]-ob[:,61]); v=ob[:,62]
    moving=np.abs(v)>0.005
    out=[]
    for L,nm in enumerate(['pre','grasped','carry','placed']):
        for mv in [False,True]:
            m=(lab==L)&(moving==mv)
            if m.sum()==0: continue
            out.append((name,nm,'fingers moving' if mv else 'static',m.sum(),np.abs(a1[m,:7]-a0[m,:7]).mean().round(3),(np.sign(a1[m,7])!=np.sign(a0[m,7])).mean().round(3)))
    return pd.DataFrame(out,columns=['env','phase','fingers','n','mean|da_arm|','a7 sign flips'])
print(pd.concat([change_stats(WA,O_tr,tr['phases'],'train'),change_stats(WA,O_tg,tg['phases'],'target')]).to_string(index=False))
```