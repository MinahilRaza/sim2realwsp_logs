HYPOTHESIS: the target environment corrupts the handle position observation (handle_pos and handle_to_eef_pos) with a constant +1 cm world-x bias and ~3 mm per-step Gaussian noise, so the policy aims the gripper ~1 cm off the lever and is slower/unreliable at grasping and turning the handle.

The noise is confined exactly to the handle_pos / handle_to_eef_pos channels (second-difference std 0.007 vs ≤0.0007 for every other channel, consistent with i.i.d. noise of σ≈3 mm), and the pre-contact mean offset is shifted by +0.0100±0.0005 m in world x in every episode regardless of door yaw, i.e. a sensor bias rather than a geometric change (a geometric change would not come with noise and would rotate with the door). Now I need to see how this translates into failure: for each matched episode I will extract the time the handle starts turning, the time the door reaches 0.3 rad, the minimal observed handle distance, and the gripper command timing, and compare train vs target. If failures are grasp misses (gripper closes near the handle but handle_qpos never increases) that confirms the mis-aim mechanism.

```python
def summarize(o, a, name):
    hq = f(o,'handle_qpos')[...,0]; hinge = f(o,'hinge_qpos')[...,0]
    d = np.linalg.norm(f(o,'handle_to_eef_pos'),axis=-1)
    rows=[]
    for e in range(o.shape[0]):
        t_turn = np.argmax(np.abs(hq[e])>0.3) if (np.abs(hq[e])>0.3).any() else -1
        t_open = np.argmax(hinge[e]>0.3) if (hinge[e]>0.3).any() else -1
        t_close = np.argmax(a[e,:,7]>0) if (a[e,:,7]>0).any() else -1
        rows.append(dict(ep=e, t_close=t_close, t_turn=t_turn, t_open=t_open, max_hq=np.abs(hq[e]).max().round(2), final_hinge=hinge[e,-1].round(3), min_d=d[e].min().round(3), d_at_close=d[e,t_close].round(3) if t_close>=0 else np.nan))
    df = pd.DataFrame(rows); print(name); print(df.to_string()); return df
df_tr = summarize(o_tr, tr['actions'][:20], "TRAIN (first 20)")
df_tg = summarize(o_tg, tg['actions'], "TARGET")
```