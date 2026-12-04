"""Hand data for the neon-city panel, read off ref.png with tools.gridcrop (reference px).

Things colour can't draw: the poles, lamps and traffic lights, the taxi, the umbrellas, the railings on the two
foreground roofs, and the crosswalk areas (the stripes inside them are found by value).
"""
import numpy as np

# poles: (x, y_top, y_bottom, width px)
POLES = [(683, 520, 890, 7), (862, 468, 672, 5), (940, 462, 612, 1.8), (985, 455, 592, 1.4), (1015, 452, 575, 1.1),
         (1228, 500, 892, 7), (1163, 466, 642, 5), (1128, 470, 600, 3.5)]
# lamp arms: a curve from the pole to the lamp head, and the head as (x, y, length)
LAMPS = [([(683, 535), (700, 512), (735, 508), (765, 511)], (757, 512, 16)),
         ([(862, 482), (872, 470), (890, 468), (905, 471)], (899, 472, 11)),
         ([(940, 472), (948, 462), (962, 461), (972, 464)], (967, 465, 8)),
         ([(1228, 515), (1215, 503), (1185, 500), (1150, 503)], (1158, 505, 16)),
         ([(1163, 478), (1155, 469), (1138, 467), (1120, 470)], (1126, 471, 11))]
# traffic lights: arm from (x0, y) to (x1, y), box (x0, y0, x1, y1), lamps [(x, y, r)] (paper = lit)
SIGNALS = [((690, 682), (765, 682), (762, 668, 818, 696), [(778, 682, 7), (800, 682, 7)]),
           ((870, 553), (925, 553), (925, 546, 962, 561), [(934, 553, 4), (950, 553, 4)]),
           ((1222, 641), (1128, 641), (1075, 627, 1128, 656), [(1092, 642, 7), (1112, 642, 7)])]
ROUND_SIGN = (678, 716, 14)
BOLLARD = [(650, 858), (664, 858), (664, 905), (650, 905)]

# the taxi, side view toward the right
TAXI = [(821, 775), (826, 769), (847, 762), (860, 748), (910, 750), (927, 763), (948, 768), (957, 774), (958, 786),
        (953, 798), (900, 800), (850, 800), (823, 791)]
TAXI_WINDOWS = [(857, 763), (866, 752), (905, 753), (921, 768), (918, 779), (858, 778)]
TAXI_BELT = [(822, 783), (945, 786)]
TAXI_WHEELS = [(848, 796, 7), (925, 798, 7.5)]
TAXI_ROOF = (880, 744, 4.5)
TAXI_LIGHTS = [(824, 777, 3), (945, 788, 3.5)]

# umbrellas: (left x, rim y, right x, top y) - clear plastic, a dome with ribs
UMBRELLAS = [(1029, 813, 1076, 797), (1059, 801, 1103, 786), (721, 768, 765, 752), (743, 758, 786, 741),
             (819, 684, 857, 667), (1165, 705, 1200, 688), (1174, 779, 1221, 760), (1242, 830, 1296, 806)]
# boxes that hold one walker each (their silhouettes come from the reference's black)
WALKERS = [(1033, 815, 1066, 880), (1062, 802, 1096, 872), (733, 768, 756, 824), (757, 760, 781, 814),
           (832, 684, 848, 722), (1177, 705, 1196, 752), (1188, 779, 1212, 832), (1255, 830, 1295, 892),
           (889, 615, 905, 654), (914, 598, 928, 632)]

# crosswalk areas: stripes inside them are the bright parts
# the two side crossings, re-read at 3x (review: the first version ran onto the sidewalk): parallelograms
# (top-left, top-right, bottom-right, bottom-left) and the number of stripes in each
SIDE_CROSS_L = [(460, 967), (619, 965), (526, 1078), (382, 1080)]
SIDE_CROSS_R = [(1232, 968), (1360, 968), (1404, 1078), (1257, 1080)]
# the curb each side crossing starts from (the stripes are painted on the road, below the curb)
SIDE_CURBS = [[(372, 964), (500, 963), (628, 958)], [(1222, 957), (1330, 963), (1446, 985)]]
SIDE_BARS = {'L': (8, 0.58), 'R': (10, 0.6)}

CROSSWALKS = [[(762, 826), (1168, 826), (1172, 907), (728, 907)],
              SIDE_CROSS_L, SIDE_CROSS_R]

# railings on the foreground roofs: (top rail, bottom rail, posts every n px)
RAILINGS = [([(92, 672), (236, 678)], [(92, 735), (236, 730)], 22),
            ([(1596, 622), (1822, 626)], [(1596, 660), (1822, 662)], 24),
            ([(1600, 636), (1920, 776)], [(1600, 670), (1920, 815)], 22),
            ([(242, 113), (510, 113)], [(242, 133), (510, 133)], 13),          # the left block's roof railing
            ([(510, 113), (668, 190)], [(510, 133), (668, 207)], 13)]

# the far crosswalk: stripes too small to find, drawn as (x, width) along one band
FAR_STRIPES = [(958 + 12.5 * i, 6.5) for i in range(14)]
FAR_BAND = (600, 616)


def crosswalk_stripes(x0=737, pitch=31.8, n=14, w=19, top=827, side_bars=None):
    """Stripe quads (reference px). The main crossing's stripe edges run to the vanishing point; the two side
    crossings have stripes across them, tilted with their near edge."""
    vx, vy = 1062, 470
    out = []
    for i in range(n):                                    # main crossing: bottom edge at y 905
        xa, xb = x0 + pitch * i, x0 + pitch * i + w
        ya, yb = 905, top
        f = (ya - yb) / (ya - vy)
        out.append([(xa + (vx - xa) * f, yb), (xb + (vx - xb) * f, yb), (xb, ya), (xa, ya)])
    sb = side_bars or SIDE_BARS
    for q, (n, fill) in ((SIDE_CROSS_L, sb['L']), (SIDE_CROSS_R, sb['R'])):
        tl, tr, br, bl = (np.array(p, float) for p in q)
        for i in range(n):                                 # bars stacked down the parallelogram
            t0, t1 = i / n, (i + fill) / n
            l0, l1 = tl + (bl - tl) * t0, tl + (bl - tl) * t1
            r0, r1 = tr + (br - tr) * t0, tr + (br - tr) * t1
            out.append([tuple(l0), tuple(r0), tuple(r1), tuple(l1)])
    return out

# awnings: boxes (x0, y0, x1, y1) that hold one awning; its shape is the red/green colour inside the box
AWNINGS = [(761, 604, 817, 650), (1286, 698, 1347, 767), (1324, 757, 1510, 824), (296, 766, 397, 827),
           (1242, 631, 1307, 695), (601, 675, 735, 771)]
# potted plants: foliage centre and radius, pot quad
PLANTS = [((428, 866), 15, [(416, 879), (442, 879), (438, 904), (420, 904)]),
          ((611, 824), 15, [(602, 835), (624, 835), (621, 851), (605, 851)]),
          ((632, 803), 13, [(624, 813), (642, 813), (640, 830), (626, 830)]),
          ((318, 874), 12, [(308, 884), (330, 884), (327, 900), (311, 900)])]

# the far towers at the end of the street, read at 4x: one skyline polygon, fading into the glow below y 400
TOWERS = [(991, 445), (991, 256), (1035, 256), (1035, 295), (1052, 295), (1052, 335), (1059, 335), (1059, 366),
          (1063, 362), (1074, 362), (1074, 378), (1081, 384), (1088, 384), (1090, 363), (1101, 363), (1101, 326),
          (1133, 326), (1133, 345), (1139, 345), (1139, 288), (1172, 285), (1172, 445)]
ANTENNAS = [((1003, 244), (1003, 256)), ((1018, 247), (1018, 256)), ((1117, 300), (1117, 326)),
            ((1050, 283), (1050, 295))]
# the far road: lane lines, read off the reference (they meet beyond the glow)
LANES = [[(1036, 622), (1093, 478)], [(1041, 622), (1097, 478)], [(1124, 622), (1104, 478)]]
STOP_LINES = [[(1060, 560), (1112, 560)], [(1052, 586), (1116, 586)]]

# the near left building, drawn as a box (read at 2x): the colour art's black is ragged, the building isn't
FGL_WALL = [(0, 758), (290, 721), (296, 728), (308, 1080), (0, 1080)]
FGL_HOUSING = [(0, 622), (88, 624), (92, 702), (0, 714)]
FGL_ROOF = [(92, 690), (236, 690), (290, 721), (0, 758), (0, 714), (92, 702)]
FGL_WINDOW = [(70, 945), (220, 870), (235, 1010), (90, 1065)]
FGL_MULLION = [(152, 905), (164, 1038)]
FGL_RIMS = [[(0, 758), (290, 721)], [(0, 822), (290, 740)], [(292, 728), (306, 1080)], [(88, 624), (92, 702)]]
LIGHTBOX = [(308, 925), (372, 922), (378, 1080), (312, 1080)]
FGL_PARAPET = [(0, 760), (290, 722), (291, 740), (0, 822)]
FGL_SEAMS = [[(62, 830), (66, 1080)], [(196, 790), (204, 870)], [(250, 760), (258, 1080)]]

# the taxi as a solid seen from above and to the side (read at 8x): its top planes catch the street light, its
# side is in shade, the glass is dark with a highlight; these replace the flat silhouette above
TAXI = [(820, 779), (824, 771), (845, 763), (857, 760), (866, 748), (905, 749), (917, 757), (930, 765), (950, 768),
        (959, 773), (961, 784), (958, 797), (944, 801), (930, 806), (860, 806), (835, 803), (820, 795)]
TAXI_ROOF_PLANE = [(857, 760), (866, 748), (905, 749), (902, 755), (870, 756), (862, 762)]
TAXI_TRUNK = [(820, 779), (824, 771), (845, 763), (857, 760), (862, 762), (858, 778), (826, 781)]
TAXI_SIDE_GLASS = [(862, 762), (870, 756), (902, 755), (906, 778), (858, 778)]
TAXI_WINDSHIELD = [(902, 755), (905, 749), (917, 757), (930, 765), (916, 768), (911, 780), (906, 778)]
TAXI_HOOD = [(916, 768), (930, 765), (950, 768), (959, 773), (951, 785), (911, 780)]
TAXI_WINDOWS = TAXI_SIDE_GLASS
TAXI_BELT = [(822, 784), (911, 787), (950, 789)]
TAXI_PILLARS = [((882, 756), (883, 778)), ((902, 755), (906, 778))]
TAXI_WHEELS = [(848, 799, 7.5), (921, 800, 7.5)]
TAXI_LIGHTS = [(823, 779, 2.5), (944, 790, 4)]
TAXI_ROOF = (885, 745, 4.5)

# re-read against the reference at 5.7x (round 3 review: the first read had the roof far too small, so the car
# read as a flat cut-out): a broad lit roof, the side glass under it, a sloped windshield, the hood running down
TAXI = [(819, 788), (821, 772), (843, 763), (857, 747), (905, 748), (920, 760), (952, 770), (956, 778), (953, 792),
        (940, 800), (860, 801), (825, 797)]
TAXI_ROOF_PLANE = [(843, 763), (857, 747), (905, 748), (920, 760), (905, 763)]
TAXI_TRUNK = [(821, 772), (843, 763), (852, 763), (848, 779), (820, 781)]
TAXI_SIDE_GLASS = [(852, 763), (899, 763), (899, 778), (850, 779)]
TAXI_WINDSHIELD = [(899, 763), (905, 763), (920, 760), (907, 778), (899, 778)]
TAXI_HOOD = [(920, 760), (952, 770), (956, 778), (942, 788), (907, 778)]
TAXI_WINDOWS = TAXI_SIDE_GLASS
TAXI_BELT = [(821, 785), (906, 787), (950, 790)]
TAXI_PILLARS = [((875, 763), (875, 779)), ((899, 763), (899, 778))]
TAXI_WHEELS = [(846, 794, 7.5), (917, 797, 7.5)]
TAXI_LIGHTS = [(822, 777, 2.5), (946, 789, 3.5)]
TAXI_ROOF = (884, 744, 4.5)

# the near right building, drawn the same way (read at 2x, round 4): a block whose parapet runs down to the
# right, a lit window with one mullion, a roof deck behind a railing, an AC housing and a taller block behind
FGR_WALL = [(1534, 664), (1542, 657), (1596, 660), (1708, 660), (1708, 618), (1832, 618), (1832, 555), (1920, 545),
            (1920, 1080), (1530, 1080)]
FGR_PARAPET = [(1542, 660), (1920, 860), (1920, 880), (1542, 676)]
FGR_DECK = [(1546, 655), (1598, 634), (1708, 634), (1708, 716)]
FGR_WINDOW = [(1597, 838), (1736, 953), (1736, 1078), (1596, 1000)]
FGR_MULLION = [(1664, 893), (1666, 1036)]
FGR_RIMS = [[(1542, 660), (1920, 860)], [(1542, 662), (1536, 1080)], [(1542, 780), (1920, 975)],
            [(1710, 620), (1806, 620)], [(1710, 621), (1710, 712)], [(1832, 556), (1920, 556)],
            [(1832, 557), (1832, 720)]]
FGR_SEAMS = [[(1585, 700), (1590, 800)], [(1780, 820), (1788, 1080)], [(1870, 850), (1876, 1080)]]

# round 5: the two left awnings drawn from hand shapes (the colour-found ones had ragged, scalloped tops);
# (back edge, front edge) as two point pairs; the valance hangs below the front edge
HAND_AWNINGS = [([(291, 764), (398, 767)], [(298, 816), (404, 830)]),
                ([(592, 708), (688, 669)], [(606, 752), (690, 724)])]
AWNINGS = [b for b in AWNINGS if b not in ((296, 766, 397, 827), (601, 675, 735, 771))]
# shop fronts on the left street level: (box, mullion xs) - the glass is paper, the goods inside a light tone
SHOPFRONTS = [((392, 800, 642, 905), [440, 492, 545, 596]),
              ((300, 828, 392, 905), [345])]
# re-read at 3x (round 5): the shop window is narrower, with three mullions; the plants are bigger
SHOPFRONTS = [((433, 800, 566, 884), [470, 500, 531]),
              ((297, 822, 398, 905), [])]
PLANTS = [((428, 864), 20, [(414, 880), (444, 880), (440, 904), (418, 904)]),
          ((612, 826), 16, [(602, 838), (624, 838), (621, 852), (605, 852)]),
          ((632, 805), 14, [(623, 816), (643, 816), (641, 831), (625, 831)]),
          ((318, 877), 17, [(306, 890), (330, 890), (327, 905), (309, 905)])]
