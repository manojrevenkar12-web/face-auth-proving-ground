# 3. The duplicate-check threshold scales with the enrolled population

Status: accepted

The chance that a new person collides with someone enrolled is 1 - (1 - q)^N. A threshold chosen for 1:1
authentication flags almost every newcomer once N is in the tens of thousands. The duplicate check sets its
threshold from a fitted impostor tail so that FPIR stays at the target as N grows, and reports the cost: the
share of returning people it then misses. Where that cost becomes unacceptable is the point where a face
alone cannot carry uniqueness and a stronger modality (iris) has to.
