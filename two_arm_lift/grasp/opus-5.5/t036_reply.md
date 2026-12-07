HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 6-7 steps after the policy's state-driven lift/pull begins. Shifting robot0's close decision earlier (anticipation) restores the training timing.

The attribution shows that robot0's close decision is an "arrival" detector. The rise of the a[7] pre-activation over the last 8 approach steps (+0.93) comes mainly from robot0's joint velocities (+0.31: the arm decelerating) and its relative position to handle0 (+0.27). Both inputs also drive the arm, so an input-side lead would disturb arm control. The output threshold shift (bias on a[7]) is therefore the cleanest way to implement "close a few steps before arrival". Its size follows from the ramp slope (about 0.12 per step) times the extra closing time (about 7 steps), roughly 0.5-0.8. The risk is closing before the arm has arrived. So for each δ I will check where robot0's grip site is at the predicted contact: its distance from the grip-site position at the original close onset, compared with the training reference. For more initial states I will run the windowed gripper loop on all 100 training trajectories with the target ramp model. The approach up to the close onset is nearly the same in both environments, so these serve as 100 extra target-like cases. A δ passes if contact comes back to about 9 steps after the original onset without moving the contact position meaningfully before arrival (displacement no smaller than the training reference).

```python
def lead_eval(Wd, d, idx, r, alpha):
    out=[]
    for e in idx:
        o=d['obs'][e]; tc=close_onset(W,o)
        if tc<0: continue
        ct=window_loop(Wd,o,r,alpha,max(tc-12,1))
        if ct<0: continue
        disp=np.linalg.norm(o[ct,54:57]-o[tc,54:57]); d0c=np.linalg.norm(o[ct,13:16]); d0tc=np.linalg.norm(o[tc,13:16])
        out.append((ct-tc, disp, d0c-d0tc))
    return np.array(out)
R_ref = lead_eval(W, tr, range(100), 0.211, 0.318)
print('REF train env orig: contact-onset med %.1f p10 %.1f p90 %.1f | disp med %.4f p10 %.4f | d0(contact)-d0(onset) med %.4f p90 %.4f'%(np.median(R_ref[:,0]),*np.percentile(R_ref[:,0],[10,90]),np.median(R_ref[:,1]),np.percentile(R_ref[:,1],10),np.median(R_ref[:,2]),np.percentile(R_ref[:,2],90)))
for dl in [0.0,0.3,0.5,0.7,0.9]:
    Wd=edit_bias7(W,dl)
    R = lead_eval(Wd, tr, range(100), 0.111, 0.263)
    Rt = lead_eval(Wd, tr, range(100), 0.211, 0.318)
    print('delta %.1f TARGET-ramp on 100 train trajs: contact-onset med %.1f p10 %.1f p90 %.1f | early(<0) %d | disp med %.4f | d0 diff med %.4f p90 %.4f || TRAIN-ramp contact-onset med %.1f p10 %.1f, early %d'%(
        dl,np.median(R[:,0]),*np.percentile(R[:,0],[10,90]),(R[:,0]<0).sum(),np.median(R[:,1]),np.median(R[:,2]),np.percentile(R[:,2],90), np.median(Rt[:,0]),np.percentile(Rt[:,0],10),(Rt[:,0]<0).sum()))
```