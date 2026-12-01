"""Page geometry shared by prep.py and panel.py: the samurai-duel reference (1184 x 1760) on a B4-width sheet."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
RW, RH = 1184, 1760
PPM = 8.0
M = 88                                   # margin, px (11 mm)
S = 1880 / RW                            # reference px -> page px
PW, PH = 1880, round(RH * S)             # the panel
W, H = PW + 2 * M, PH + 2 * M
LPI = 60
