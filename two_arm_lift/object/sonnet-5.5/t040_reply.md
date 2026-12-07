HYPOTHESIS: the target pot is larger in body (wall at ±8.4 cm, rim and loop tops 2.8 cm higher) and its handles sit 1.4 cm farther out. The open-loop descent with slow lateral feedback brings a finger pad down on the raised rim or loop before the gripper is positioned to straddle a bar.

The surrogate plus contact check reproduces the recorded difference. Clean approaches are 53% / 68% (robot0 / robot1) in training geometry vs 16% / 37% in target geometry, and on the 20 recorded seeds 15% / 40%, consistent with the recorded 30% clean in the target. So I now have an offline score on 100 starts per geometry.

I'll evaluate a small set of physically motivated candidates rather than a search:
- (P2) lateral-reading gain on the horizontal gripper-to-handle inputs. k ≈ 1.6 compensates for the rim being reached after 5.0 instead of 7.8 cm of descent; k ≈ 2.3 additionally covers the 1.4 cm longer lateral distance; k = 3 is a stress check.
- (P3) shoulder descent drive reduced by D = 1.
- the combination of both.

A good fix should raise target clean fractions to at least the training-geometry level without lowering the training-geometry ones.

```python
cands={'P2 k1.6':edit_g2h_lat(Wt,1.6),'P2 k2.3':edit_g2h_lat(Wt,2.3),'P2 k3':edit_g2h_lat(Wt,3.0),
       'P3 D1':edit_j1(Wt,1.0),'P2k2.3+P3D1':edit_j1(edit_g2h_lat(Wt,2.3),1.0)}
for nm,Wc in cands.items():
    o,_=surrogate_clean(Wc,init_tg,0.084); rep(o,nm+' | TARGET')
    o,_=surrogate_clean(Wc,init_tr,0.07); rep(o,nm+' | TRAIN ')
```