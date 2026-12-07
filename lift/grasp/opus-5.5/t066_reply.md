HYPOTHESIS: The target cube is about 3x heavier. In marginal grasps the policy's "holding" detectors (h1[125], h1[64]) end up halfway between reach and hold. In training the light cube still jiggles up under the resulting chatter, but the heavy cube stays put, so the policy sits in a half-reach, half-hold equilibrium that presses down instead of lifting. These stalls, which never occur in training, cause most target failures.

The unit decomposition shows the 29 mm/step gap between normal lift-off states and stall states is spread over about 15 units. The two largest are the holding detectors: h1[64] is -0.89 in lift-off, -0.97 in hold and +0.98 in reach, but +0.49 in stalls; h1[125] is +0.96 in lift-off and +0.99 in hold, but only +0.16 in stalls (-0.99 in reach). Many other units also sit at reach-like values in the stalls. So the network has not recognised these marginal grasps as "holding", and its whole lift program stays off rather than just being too weak. I will find which inputs keep the holding detectors from switching on. On the stall states I will swap each input group for its mean in normal lift-off states and record the change in the pre-activations of h1[125] and h1[64] and in the vertical command. If one or two physically meaningful inputs dominate (finger opening for a tilted cube, cube tilt, or the grip-to-centre offset), an edit making "fingers closed on the cube" sufficient for holding is a coherent, general fix. If the attribution is diffuse, a targeted edit is not supported.

```python
def group_swap(S, ref_mean, W=Wor, units=(125,64,191,218)):
    _,_,_,p1,h1,_=policy_forward(W,S); u0=uz(policy_act(W,S))*1e3
    rows=[]
    for g,sl_ in OBS_FIELDS.items():
        Sc=S.copy(); Sc[:,sl_]=ref_mean[sl_]
        _,_,_,p1c,_,_=policy_forward(W,Sc); u1=uz(policy_act(W,Sc))*1e3
        rows.append([g]+[np.mean(p1c[:,u]-p1[:,u]) for u in units]+[np.mean(u1-u0)])
    D_=pd.DataFrame(rows,columns=['group']+[f'dpre{u}' for u in units]+['duz'])
    print("base pre-act:", {u:round(float(p1[:,u].mean()),2) for u in units}, "ref pre-act:", {u:round(float(policy_forward(W,ref)[3][:,u].mean()),2) for u in units}, "base uz %.1f"%u0.mean())
    return D_
print(group_swap(stall_S, ref.mean(0)).round(2).to_string())
```