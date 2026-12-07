HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy's arm sequence (descend → lift/carry) runs on internal timing cues from arm and carton state, while its gripper inputs only modulate it. In the target the hand therefore moves on before the fingers close, and the carton gets knocked over or never squeezed.

Normalisation is not the problem: target finger velocities fall well within the training range in normalised units (±1.7 vs ±3). The network weights gripper inputs moderately (column norms ~3) and the carton-relative position more strongly (~5), so the timing relies heavily on milk_to_eef_pos and arm velocities. Before choosing a fix I want an overview of how each target episode fails and what distinguishes the 10 successes. For every target episode I'll extract close onset, the first step the carton moves more than 1 cm, the step it tips (centre z < 0.86 m), finger width at those moments, and grasp onsets/losses. If successes are those where contact happened to occur before the hand moved (e.g. carton orientation aligned with the fingers), that narrows the target behaviour the fix must produce.

```python
def summarize(O,A,P,e):
    mz=O[e,:,9]; mxy=O[e,:,7:9]; w=O[e,:,60]-O[e,:,61]
    moved=np.where(np.linalg.norm(mxy-mxy[0],axis=1)>0.01)[0]; mv=moved[0] if len(moved) else -1
    tip=np.where(mz<0.86)[0]; tp=tip[0] if len(tip) else -1
    g=P[e,:,1].astype(int); onsets=np.where(np.diff(g)==1)[0]+1
    # carton yaw rel gripper approx: angle of milk quat vs eef quat around z -> use milk_to_eef_quat later
    return dict(move=mv, w_move=round(w[mv],4) if mv>=0 else None, tip=tp, w_tip=round(w[tp],4) if tp>=0 else None,
                grasp_onsets=list(onsets[:5]), n_grasp_steps=int(g.sum()), lift=int(P[e,:,2].sum()))
rows=[]
for e in range(20):
    d=summarize(O_tg,A_tg,tg['phases'],e); d['seed']=tg_seed[e]; d['succ']=bool(tg['success'][e]); d['close_on']=otg_[e]
    dt=summarize(O_tr,A_tr,tr['phases'],idx[e]); d['TR_move']=dt['move']; d['TR_w_move']=dt['w_move']; d['TR_tip']=dt['tip']; d['TR_grasp']=dt['grasp_onsets'][:2]
    rows.append(d)
print(pd.DataFrame(rows).to_string())
```