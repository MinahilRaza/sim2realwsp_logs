HYPOTHESIS: The target cube is about 3x heavier. Held cubes in the target slip out suddenly with no gradual tilt or creep beforehand, which points to a transient load spike (vertical acceleration from the policy's bang-bang arm commands, or a brief grip relaxation) exceeding a friction margin that is now about 3x smaller.

The tilt analysis splits the falls into two kinds. The training falls (ep8, ep15) are slow pivots: cube tilt grows from 10° to 30° over about 15 steps at large horizontal offsets (about 31 mm), a known training-environment failure. The two target falls have no precursor: tilt stays at 1.4° (ep0) or 9° (ep8), the offset stays constant, and the cube is gone within about 3 steps. Stable-hold tilt and offset are similar in both environments. So the target falls are a different, load-limited mechanism. I will print every step for the 12 steps before each target fall: vertical velocity and acceleration of gripper and cube, the vertical command, individual finger positions and velocities, and the reconstructed grip command c. I will compare these with the distribution of the same quantities during stable target holds. If the step just before release shows an unusually large upward acceleration of the gripper (or a finger moving outwards), the trigger is an inertial or grip transient. That would make "act more gently with a heavy payload" the cause-level fix.

```python
def fall_detail(O,A,i,tf,k=12):
    X=O[i]; ez=X[:,47]; cz=X[:,2]; c=grip_c(A[i,:,7])
    vz=np.diff(ez,prepend=ez[0]); az=np.diff(vz,prepend=vz[0])
    print(f"ep{i} fall@{tf}:  t  cz     off     vz_e(mm) az_e(mm) uz_cmd  a7    c    f1      f2      fv1    fv2")
    for t in range(tf-k,tf+3):
        print(f"   {t:3d} {cz[t]:.4f} {cz[t]-ez[t]:+.4f} {vz[t]*1e3:+6.2f} {az[t]*1e3:+6.2f} {uz(A[i,t:t+1])[0]*1e3:+6.1f} {A[i,t,7]:+.2f} {c[t]:+.1f} {X[t,56]:+.4f} {X[t,57]:+.4f} {X[t,58]:+.3f} {X[t,59]:+.3f}")
fall_detail(Otg,Atg,0,149); fall_detail(Otg,Atg,8,119)
AZ=[];
for i in range(20):
    X=Otg[i]; m=X[:,2]>0.845; ez=X[:,47]; vz=np.diff(ez,prepend=ez[0]); az=np.diff(vz,prepend=vz[0])
    AZ.append(az[m])
AZ=np.concatenate(AZ)*1e3
print("target stable-hold az_e mm/step^2 pct 1,5,50,95,99:", np.round(np.percentile(AZ,[1,5,50,95,99]),2))
```