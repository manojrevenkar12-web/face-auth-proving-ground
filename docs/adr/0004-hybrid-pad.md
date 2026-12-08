# 4. Presentation-attack detection is a hybrid of hand features and a CNN

Status: accepted

Screens and paper leave periodic patterns (moire, halftone dots) a Fourier transform finds directly, and
reduce dynamic range and colour variety in ways a histogram shows. A small CNN learns texture cues the hand
features miss. A logistic layer over both is cheap on a phone, explains itself through the hand features, and
in the dev study generalised better to attacks outside the training ranges than either part alone.
