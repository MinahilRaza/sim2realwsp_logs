HYPOTHESIS: The target cube is larger (half side ~2.4–2.5 cm vs 2.0–2.2 cm) and heavier, so (1) the policy's untrained response to the wider/asymmetric finger readings plus impedance sag lets the held cube drift below the 4 cm threshold, and (2) the policy's lateral descent offset along the finger axis makes fingers land on top of the bigger cube in some approaches.

Ep 2 shows the collision mode clearly: the descent arrives with g2c_y ≈ +1.5 cm (cube offset along the finger axis), the eef stalls at z ≈ 0.857 (fingertips resting on the 4.9 cm cube's top, cube top at 0.849), the policy closes anyway (a7 → +1 at t≈78 with g2c_z ≈ −3.2 cm), lifts nothing, re-opens, and retries the identical approach five times — each retry stalls again at z ≈ 0.856–0.859 with g2c_y ≈ 0.5–1 cm, so the policy's recovery exists but the deterministic retry repeats the same offset. I now want to quantify the lateral offset statistics (y and x along the finger axis) during the descent in train vs target, check whether the policy aligns the gripper yaw to the cube yaw (if not, the margin at 45° yaw for a 4.9 cm cube is only ~0.5 cm), and relate the collision episodes to the offset+extent model so that I can predict how much a set-point correction would reduce collisions.

```python
from scipy.spatial.transform import Rotation as R
def yaw_of(q):  # quat x,y,z,w -> yaw about z of local y axis
    v = R.from_quat(q).apply(np.array([0,1,0.])); return np.degrees(np.arctan2(v[1], v[0]))
rows=[]
for env,o,a,d in [('train',otr,atr,dtr),('target',otg,atg,dtg)]:
    for i in range(o.shape[0]):
        t = d.t[i]; 
        if pd.isna(t): continue
        t=int(t); s=max(20,t-25)
        seg=o[i,s:t]
        fa_ = finger_axis(o[i,t,48:52])  # gripper y axis in world
        g2c = seg[:,7:10]
        off_f = g2c[:,:2] @ fa_[:2]/np.linalg.norm(fa_[:2])   # offset along finger axis
        perp = np.array([-fa_[1], fa_[0]])/np.linalg.norm(fa_[:2]); off_p = g2c[:,:2]@perp
        cy = yaw_of(o[i,t,3:7]); ey = yaw_of(o[i,t,48:52])
        rel = ((cy-ey)+45)%90-45
        rows.append(dict(env=env, ep=i, t=t, succ=bool(d.succ[i]), hs=d.hs[i], g2cy=g2c[-5:,1].mean(), g2cx=g2c[-5:,0].mean(),
                         off_f=off_f[-5:].mean(), off_p=off_p[-5:].mean(), eef_yaw=ey, cube_yaw=cy, rel=rel,
                         g2cz_on=o[i,t,9], ext=d.hs[i]*(abs(np.cos(np.radians(rel)))+abs(np.sin(np.radians(rel))))))
T2 = pd.DataFrame(rows)
for env in ['train','target']:
    s = T2[T2.env==env]
    print(env, 'n=%d  off_f mean %.4f sd %.4f | off_p mean %.4f sd %.4f | g2cy mean %.4f | eef_yaw mean %.1f sd %.1f | corr(eef_yaw, cube_yaw mod90) %.2f | g2cz_on mean %.4f'
          % (len(s), s.off_f.mean(), s.off_f.std(), s.off_p.mean(), s.off_p.std(), s.g2cy.mean(), s.eef_yaw.mean(), s.eef_yaw.std(),
             np.corrcoef(s.eef_yaw, s.rel)[0,1], s.g2cz_on.mean()))
s = T2[T2.env=='target']; print(s[['ep','succ','hs','off_f','off_p','rel','ext','g2cz_on']].round(4).to_string(index=False))
```