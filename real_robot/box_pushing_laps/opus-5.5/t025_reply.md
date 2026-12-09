HYPOTHESIS: Reach is not the problem. At matched arm configurations the forearm point sits at the same horizontal position in the base frame (target − train = +1.1 cm forward, 0 cm sideways), so the level body and lower sh1 mostly just lower the forearm. The remaining candidates for the lost contact and repeated sweeps are the velocity clip and the extra command latency, possibly with different box sliding on the real floor.

The forearm-point check rules out reduced reach. The target robot nevertheless circles about 10 cm farther out with about half the forearm proximity, so contact is being lost dynamically. Two mechanisms are left. (a) Commands that arrive late and clipped make the robot drift out of its contact orbit. (b) The box slides away faster or farther after each push on the real floor, so the forearm loses it. Next I'll compute box speed from 0.1 s mocap differences in both environments, overall and while the forearm is near. I'll also measure how far the box keeps sliding after contact ends, and how long contact episodes (near=1 runs) last. Much higher box speeds or longer post-contact slides in the target would point to box/floor physics. Similar box behaviour with shorter contact episodes and the robot drifting away would point to the command path.

```python
def box_speed(xy, t, w=5):
    v=np.full(len(xy),np.nan); v[w:]=np.hypot(*(xy[w:]-xy[:-w]).T)/(t[w:]-t[:-w]); return v
def runs(b):
    b=np.r_[False,b,False].astype(int); d=np.diff(b); s=np.where(d==1)[0]; e=np.where(d==-1)[0]; return e-s, s, e
def contact_stats(bs, near, rbd):
    L,s,e=runs(near)
    L=L[L>=5]
    mv=bs>0.03
    return dict(bspd_med_mov=np.nanmedian(bs[mv]), bspd90=np.nanpercentile(bs[mv],90), frac_box_mov=np.nanmean(mv),
                bspd_near=np.nanmedian(bs[near&mv]) if (near&mv).any() else np.nan, near_frac=near.mean(),
                contact_run_med_s=np.median(L)*0.02 if len(L) else np.nan, contact_run_mean_s=np.mean(L)*0.02 if len(L) else np.nan,
                runs_per_min=len(L)/(len(near)*0.02/60), mov_given_near=np.nanmean(mv[near]), mov_given_notnear=np.nanmean(mv[~near]))
rtr=[]
for e in range(100):
    n=int(T['length'][e]); t=np.arange(n)*0.02
    bs=box_speed(T['box_pose'][e,:n,:2],t); near=T['phases'][e,:n,0].astype(bool)
    rtr.append(contact_stats(bs,near,None))
rtr=pd.DataFrame(rtr); print('TRAIN median\n',rtr.median().round(3).to_string())
rtg=[]
for k in range(16):
    p=P[k]; bs=box_speed(cols(p,'box_pos',3)[:,:2],p.t.to_numpy()); near=G['phases'][k,:len(p),0].astype(bool)
    rtg.append(contact_stats(bs,near,None))
rtg=pd.DataFrame(rtg); print('TARGET\n',rtg.round(3).to_string())
```