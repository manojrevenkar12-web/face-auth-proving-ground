# 1. Synthetic faces only

Status: accepted

Real face datasets carry consent, licensing and privacy obligations this repository cannot meet, and their
labels hide the factors that break face systems (camera, light, pose, attack medium). Every identity here is a
set of parameters rendered through a simulated camera, so every factor is a known dial.

Consequence: absolute error rates say nothing about real faces. What transfers is the method: how
thresholds are chosen, how regressions are caught, where the system fails as conditions or attackers change.
