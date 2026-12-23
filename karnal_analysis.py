"""Karnal | Satellite sampling, greenness and aerosols, 2020-2026.

Run python karnal_analysis.py for an offline reproduction.
Use --live --project YOUR_PROJECT_ID for a separate, authenticated refresh.
The embedded CSV snapshots are printed aggregates. No raw imagery is bundled.
"""
from io import StringIO
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd

LAND = ["crop", "built", "tree"]
FIELDS = LAND + ["aod"]
LAT, LON, RADIUS = 29.6857, 76.9905, 5000



# Each observation is recorded at the precision shown in the project outputs.
CSV = {
    "intervals": """event,start,end,crop,built,tree,aod,overlap,aod_end,coverage_end,aod_start,coverage_start
A,2022-11-05,2022-11-10,-0.02397,-0.02654,-0.04538,-0.08811,100.00000,1.84205,100.00000,1.93015,100.00000
B,2024-11-04,2024-11-09,-0.21636,-0.13294,-0.45263,1.05005,100.00000,1.92237,100.00000,0.87233,100.00000
C,2025-11-04,2025-11-06,0.19326,0.13080,0.37070,-1.06103,79.65874,0.57879,79.65874,1.63982,100.00000
D,2025-11-06,2025-11-09,-0.01161,-0.00428,-0.01437,-0.18734,79.65874,0.39145,100.00000,0.57879,79.65874
E,2026-11-09,2026-11-11,0.08356,0.06092,0.21770,-0.10977,94.70736,2.15384,100.00000,2.26361,94.70736""",
    "dates": """year,Jan,Feb,Mar,Apr,May,Jun,Jul,Aug,Sep,Oct,Nov,Dec
2020,3,3,2,4,3,4,2,1,4,7,5,5
2021,3,5,5,4,4,4,2,3,2,6,6,5
2022,1,4,6,6,5,4,1,1,3,6,5,2
2023,0,4,3,3,4,3,0,3,4,6,3,3
2024,0,3,4,1,5,4,0,1,1,6,5,4
2025,3,2,6,7,5,3,0,0,5,6,8,3
2026,2,5,3,5,6,6,2,0,3,5,5,""",
    "quality": """date,scenes,scl_pct,score_pct,combined_pct,lost_pp,score,ndvi_scl,ndvi,ndvi_diff,ndmi
2020-11-05,2,100.0000,100,100.0000,0.0000,0.8758,0.3448,0.3448,0.0000,-0.0682
2020-11-10,2,66.6176,100,66.6176,0.0000,0.8819,0.2320,0.2320,0.0000,-0.0915
2020-11-15,2,100.0000,100,100.0000,0.0000,0.7914,0.3158,0.3158,0.0000,-0.0942
2021-01-29,2,0.2503,100,0.0022,0.2481,0.1195,0.0274,0.0329,0.0055,-0.0571
2021-11-05,2,100.0000,100,100.0000,0.0000,0.8532,0.3525,0.3525,0.0000,-0.0433
2021-11-10,2,100.0000,100,100.0000,0.0000,0.8765,0.2902,0.2902,0.0000,-0.0396
2021-11-15,2,100.0000,100,100.0000,0.0000,0.8375,0.2791,0.2791,0.0000,-0.0336
2022-11-05,2,100.0000,100,92.0472,7.9528,0.6460,0.1655,0.1673,0.0018,-0.0193
2022-11-10,2,100.0000,100,100.0000,0.0000,0.7518,0.1445,0.1445,0.0000,-0.0184
2022-11-15,2,8.2406,100,7.5033,0.7373,0.2822,0.2150,0.2208,0.0058,-0.1294
2023-11-05,2,99.8359,100,99.8359,0.0000,0.8590,0.3632,0.3632,0.0000,-0.0731
2023-11-10,2,0.0099,100,0.0000,0.0099,0.0421,0.0001,NaN,NaN,NaN
2023-11-15,2,100.0000,100,100.0000,0.0000,0.8829,0.2972,0.2972,0.0000,-0.0412
2024-09-20,2,26.7734,100,24.6858,2.0876,0.4039,0.5563,0.5617,0.0054,0.1840
2024-11-04,2,100.0000,100,100.0000,0.0000,0.8453,0.3363,0.3363,0.0000,-0.0696
2024-11-09,2,100.0000,100,100.0000,0.0000,0.7049,0.1200,0.1199,-0.0001,-0.0160
2024-11-14,2,1.5538,100,0.0416,1.5122,0.4515,0.1280,0.1380,0.0100,-0.0033
2025-11-04,2,100.0000,100,97.7589,2.2411,0.7150,0.1491,0.1513,0.0022,-0.0009
2025-11-06,2,100.0000,100,100.0000,0.0000,0.8816,0.3430,0.3430,0.0000,-0.0367
2025-11-09,2,100.0000,100,100.0000,0.0000,0.8787,0.3314,0.3314,0.0000,-0.0375
2025-11-14,2,100.0000,100,100.0000,0.0000,0.8567,0.2464,0.2464,0.0000,-0.0314
2026-11-04,2,100.0000,100,100.0000,0.0000,0.8750,0.4161,0.4161,0.0000,-0.0193
2026-11-09,2,100.0000,100,100.0000,0.0000,0.7643,0.2569,0.2569,0.0000,-0.0304
2026-11-11,2,100.0000,100,100.0000,0.0000,0.8871,0.3405,0.3405,0.0000,-0.0399
2026-11-14,2,0.0187,100,0.0044,0.0143,0.1445,0.1933,0.3850,0.1916,-0.0445""",
    "weather": """year,days,dates,precip_mm,sampled_mm
2020,366,43,900.7,13.6
2021,365,49,661.3,12.7
2022,365,44,752.7,13.0
2023,365,36,876.3,19.2
2024,366,34,773.2,0.7
2025,365,48,775.0,14.9
2026,334,42,786.5,9.2""",
    "season": """month,days,dates,mean_precip,mean_tmax,wet_pct,sampled_precip
Jan,217,12,1.849,17.091,18.433,0.833
Feb,198,26,0.787,22.056,10.101,0.015
Mar,217,29,1.362,28.248,14.286,0.855
Apr,210,30,0.491,35.167,10.000,0.330
May,217,32,1.335,36.856,20.737,0.447
Jun,210,28,1.847,36.955,23.810,0.054
Jul,217,7,8.173,33.196,70.046,0.300
Aug,217,9,5.063,32.278,61.751,0.133
Sep,210,22,3.629,32.080,37.619,0.541
Oct,217,42,0.859,30.599,9.217,0
Nov,210,37,0.190,26.280,2.857,0.176
Dec,186,22,0.170,20.540,5.376,0.032""",
    "bias": """metric,all_days,selected,others,month_matched
Tmax_C,29.4034,30.5355,29.2531,29.9184
Tmin_C,18.5206,18.1436,18.5706,18.1039
Precip_mm,2.1875,0.2814,2.4405,1.2941
ET0_mm,4.1730,4.7148,4.1010,4.3856
Wet_pct,24.0697,6.0811,26.4574,15.6487""",
    "pass_rates": """condition,days,available,retained
Below_1mm,1918,400,278
At_least_1mm,608,128,18""",
    "thresholds": """cloud_limit_pct,dates,wet_dates
5,255,11
10,277,17
15,296,18
20,320,21
30,335,27
40,353,34
50,372,42
70,422,68
90,458,87""",
    "spatial": """date,method,tiles,raw_pct,no_data,shadow,vegetation,class5,water,unclassified,cloud,usable,crop_usable
2021-01-29,15,43RFP,1.1421,98.8579,0,0,0.2268,0,0,0.9153,0.2268,0.2437
2021-01-29,all,43RFN+43RFP,100,0,0,0,0.2444,0.0114,1.1672,98.5770,0.2557,0.2503
2022-11-05,15,43RFN+43RFP,100,0,0,0,99.3467,0.6533,0,0,100,100
2022-11-05,all,43RFN+43RFP,100,0,0,0,99.3467,0.6533,0,0,100,100
2022-11-10,15,43RFN,100,0,0,0,99.3400,0.6600,0,0,100,100
2022-11-10,all,43RFN+43RFP,100,0,0,0,99.3400,0.6600,0,0,100,100
2024-09-20,15,43RFP,1.1421,98.8579,0,0.0744,0.0041,0,0.0904,0.9732,0.0785,0.1015
2024-09-20,all,43RFN+43RFP,100,0,7.6399,11.2115,8.9539,0.1698,5.0883,66.9366,20.3352,26.7734
2025-11-04,15,43RFN+43RFP,100,0,0,0,99.3260,0.6740,0,0,100,100
2025-11-04,all,43RFN+43RFP,100,0,0,0,99.3260,0.6740,0,0,100,100""",
    "original": """date,original_ndvi,original_ndmi,rain14_mm,min_tile_cloud_pct,before_mask,clean_ndvi,crop_ndvi
2021-01-29,0.006989,0.097130,1.1,6.833162,0.0070,0.0142,0.0250
2024-09-20,0.113530,0.108235,139.7,2.852048,0.1122,0.4664,0.4700
2022-11-10,0.126950,-0.000892,0.1,0.932684,0.1269,0.1269,0.1437
2022-11-05,0.141364,0.021727,0.0,0.052458,0.1521,0.1521,0.1650
2025-11-04,0.141906,0.018626,5.4,0.138652,0.1322,0.1322,0.1490""",
    "matched": """event,land,overlap,ndvi0,ndvi1,ndvi,ndmi0,ndmi1,ndmi,up_pct,down_pct
A,crop,92.04722,0.16729,0.14332,-0.02397,-0.01928,-0.02155,-0.00227,22.381,77.619
A,built,99.82863,0.11631,0.08977,-0.02654,-0.00536,-0.00676,-0.00140,9.097,90.903
A,tree,97.70679,0.26969,0.22431,-0.04538,0.13669,0.12161,-0.01508,10.852,89.148
B,crop,100,0.33630,0.11995,-0.21636,-0.06961,-0.01604,0.05357,1.569,98.431
B,built,100,0.21292,0.07998,-0.13294,-0.05807,0.00612,0.06420,5.591,94.409
B,tree,100,0.62234,0.16971,-0.45263,0.13853,0.09942,-0.03911,0.403,99.597
C,crop,97.75891,0.15125,0.34451,0.19326,-0.00086,-0.03521,-0.03435,98.817,1.183
C,built,99.96990,0.09637,0.22718,0.13080,0.01241,-0.03996,-0.05237,98.589,1.411
C,tree,99.94678,0.22485,0.59555,0.37070,0.12515,0.14249,0.01734,99.741,0.259
D,crop,100,0.34297,0.33137,-0.01161,-0.03665,-0.03746,-0.00081,37.768,62.230
D,built,100,0.22721,0.22293,-0.00428,-0.03994,-0.03657,0.00338,45.165,54.834
D,tree,100,0.59552,0.58115,-0.01437,0.14246,0.14189,-0.00056,40.803,59.197
E,crop,100,0.25691,0.34047,0.08356,-0.03042,-0.03994,-0.00952,87.104,12.896
E,built,100,0.16178,0.22270,0.06092,-0.02093,-0.04423,-0.02330,86.635,13.365
E,tree,100,0.39043,0.60813,0.21770,0.14566,0.16006,0.01440,98.774,1.226""",
    "city_aqi": """date,aqi,main,stations,reference
2024-11-04,256,PM2.5,1,11
2024-11-09,138,PM10,1,12
2025-11-04,270,PM2.5,1,13""",
    "district_depth": """year,pre_m,post_m
2000,8.64,8.29
2001,8.90,8.78
2002,9.96,9.92
2003,11.07,10.98
2004,11.59,12.57
2005,12.45,12.41
2006,13.24,13.99
2007,13.95,14.54
2008,15.05,15.08
2009,15.93,16.46
2010,16.67,15.09
2011,15.80,16.67
2012,17.00,16.07
2013,17.18,17.47
2014,17.27,18.21
2015,18.07,17.99
2016,19.47,19.21
2017,20.13,19.82
2018,21.52,20.83
2019,21.70,21.31
2020,21.20,21.45
2021,21.32,20.76
2022,20.63,20.46
2023,20.30,20.58
2024,20.80,21.43""",
    "final_log": """event,crop_rate,built_rate,tree_rate,aod_rate,r_omit
A,-0.004794,-0.005307,-0.009076,-0.017621,-0.9637
B,-0.043271,-0.026588,-0.090526,0.210009,-0.8665
C,0.096632,0.065401,0.185351,-0.530516,-0.9160
D,-0.003869,-0.001428,-0.004790,-0.062447,-0.9673
E,0.041780,0.030459,0.108851,-0.054886,-0.9938""",
}


def inputs():
    """Read a new copy each time. Missing values remain missing."""
    return {key: pd.read_csv(StringIO(value)) for key, value in CSV.items()}



def analyse(events):
    """End minus start. Every complete event has weight one."""
    d = events.copy()
    for name in ["start", "end"]:
        d[name] = pd.to_datetime(d[name], errors="raise")
    d = d.sort_values("start").reset_index(drop=True)
    if d.duplicated(["start", "end"]).any() or d.event.duplicated().any():
        raise ValueError("Date pairs and event IDs must be unique")
    d["days"] = (d.end - d.start).dt.days
    if not d.days.gt(0).all() or not d.overlap.between(0, 100).all():
        raise ValueError("Invalid date ordering or missing/invalid AOD overlap")
    for field in FIELDS:
        d[field + "_rate"] = d[field] / d.days
    d["included"] = d.overlap.gt(0) & np.isfinite(d[FIELDS]).all(axis=1)
    p = d.loc[d.included].set_index("event")
    if len(p) < 3:
        raise ValueError("Fewer than three valid pairs. Inspect the exported coverage.")
    pearson = p[FIELDS].corr()
    spearman = p[FIELDS].rank(method="average").corr()
    same = p[LAND].gt(0).all(axis=1) | p[LAND].lt(0).all(axis=1)
    opposite = (p.crop * p.aod).lt(0)
    results = dict(n=len(p), opposite=int(opposite.sum()), same=int(same.sum()),
                   r=pearson.loc["aod", "crop"], rho=spearman.loc["aod", "crop"],
                   r_rate=p.crop_rate.corr(p.aod_rate))
    sensitivity = []
    for size in [1, 2]:
        if len(p) - size < 3:
            continue
        for omit in combinations(p.index, size):
            other = p.drop(list(omit))
            sensitivity.append({"omit": "+".join(omit), "remaining": len(other),
                                "r": other.crop.corr(other.aod)})
    for cut in [0, 80, 90, 95]:
        group = p[p.overlap >= cut]
        sensitivity.append({"omit": f"Require AOD >= {cut}% area", "remaining": len(group),
                            "r": group.crop.corr(group.aod) if len(group) >= 3 else np.nan})
    return d, pearson, spearman, pd.DataFrame(sensitivity), results


def audit(t):
    """Check printed totals, compatible denominators and rounding tolerances."""
    d, pearson, _, sens, r = analyse(t["intervals"])
    w, m, s, q = [t[x] for x in ["weather", "matched", "spatial", "quality"]]
    c, p = t["dates"].set_index("year"), t["pass_rates"]
    checks = {}

    def check(label, value):
        checks[label] = bool(value)
        if not checks[label]:
            raise ValueError("Failed check: " + label)

    check("Calendar and image counts", w.days.sum() == 2526 and w.dates.sum() == 296)
    check("Counts by year", np.array_equal(c.sum(axis=1), w.set_index("year").loc[c.index, "dates"]))
    check("Counts by month", np.array_equal(c.sum(), t["season"].dates))
    check("Annual precipitation sum", np.isclose(w.precip_mm.sum(), 5525.7))
    check("Precipitation on selected days", np.isclose(w.sampled_mm.sum(), 83.3))
    check("Acquisition accounting", p.available.sum() == 528 and p.retained.sum() == 296)
    check("Cutoff cross-check", t["thresholds"].query("cloud_limit_pct == 15").dates.iloc[0] == 296)
    parts = ["no_data", "shadow", "vegetation", "class5", "water", "unclassified", "cloud"]
    check("Pixel classification totals", (s[parts].sum(axis=1).sub(100).abs() < 0.001).all())
    check("Diagnostic dates", len(q) == 25 and q.date.nunique() == 25)
    check("Rejected values remain missing", q.ndvi.isna().equals(q.combined_pct.eq(0)))
    check("Three land groups per event", len(m) == len(d)*3 and not m.duplicated(["event", "land"]).any())
    check("NDVI endpoint precision", (m.ndvi1-m.ndvi0-m.ndvi).abs().max() < 0.000016)
    check("NDMI endpoint precision", (m.ndmi1-m.ndmi0-m.ndmi).abs().max() < 0.000016)
    check("AOD endpoint precision", (d.aod_end-d.aod_start-d.aod).abs().max() < 0.000016)
    check("Matched NDVI agrees", np.allclose(m.pivot(index="event", columns="land", values="ndvi").loc[d.event, LAND],
                                               d[LAND], atol=1e-7))
    check("Shared AOD area", d.overlap.le(d[["coverage_start", "coverage_end"]].min(axis=1)).all())
    check("Nine distinct endpoints", len(set(d.start) | set(d.end)) == 9)
    check("Reported direction counts", r["same"] == 5 and r["opposite"] == 3)
    check("Reported Pearson coefficients", np.allclose(pearson.loc["aod", LAND],
                                                    [-.9575, -.9431, -.9378], atol=.00011))
    check("Daily rates", np.allclose(d[[x+"_rate" for x in FIELDS]],
                         t["final_log"].set_index("event").loc[d.event, [x+"_rate" for x in FIELDS]], atol=.0000035))
    check("Omission checks", np.allclose(sens.r.iloc[:5], t["final_log"].set_index("event").loc[d.event, "r_omit"], atol=.00011))
    return pd.DataFrame(list(checks.items()), columns=["check", "pass"])


def selection_tables(t):
    """Denominators are calendar days, available days and reference crop area."""
    w = t["weather"].copy()
    w["missed_mm"] = w.precip_mm - w.sampled_mm
    w["sampled_pct"] = 100 * w.sampled_mm / w.precip_mm
    p = t["pass_rates"].copy()
    p["pass_pct"] = 100 * p.retained / p.available
    p["seen_pct"] = 100 * p.available / p.days
    q = t["quality"]
    g = pd.DataFrame({"minimum_crop_pct": [20, 50, 70, 80, 90, 95, 100]})
    g["dates"] = [int(q.combined_pct.ge(c).sum()) for c in g.minimum_crop_pct]
    return w, p, g



def district_context(t):
    """District endpoints and scenarios. No projection of future well depth."""
    depth = t["district_depth"].set_index("year")
    rows = []
    for start in [2000, 2020]:
        for season in ["pre_m", "post_m"]:
            first, last = depth.loc[start, season], depth.loc[2024, season]
            rows.append(dict(start=start, end=2024, season=season, first_m=first,
                             last_m=last, difference_m=last-first,
                             endpoint_m_per_year=(last-first)/(2024-start)))
    # CGWB National Compilation 2024, Haryana row 11. Unit = hectare-metre.
    resource, irrigation, industrial, domestic = 105847.37, 172316.96, 3603.45, 8100.38
    scenarios = pd.DataFrame({"irrigation_cut_pct": [0, 10, 20, 30]})
    scenarios["irrigation_ha_m"] = irrigation * (1 - scenarios.irrigation_cut_pct / 100)
    scenarios["total_ha_m"] = scenarios.irrigation_ha_m + industrial + domestic
    scenarios["gap_ha_m"] = scenarios.total_ha_m - resource
    scenarios["extraction_pct"] = 100 * scenarios.total_ha_m / resource
    return pd.DataFrame(rows), scenarios


def diagnostics(t):
    """Descriptive conversions from the supplied summaries."""
    d = t["intervals"]
    total, selected = t["weather"][["precip_mm", "sampled_mm"]].sum()
    aqi = t["city_aqi"].set_index("date").aqi
    stats = {
        "precipitation_omitted_mm": total-selected,
        "precipitation_omitted_pct": 100*(total-selected)/total,
        "paired_cpcb_aqi_difference_2024": aqi["2024-11-09"]-aqi["2024-11-04"],
    }
    for cut in [0.00, 0.02, 0.05]:
        keep = d.crop.abs() > cut
        stats[f"events_above_{cut:.2f}"] = int(keep.sum())
        stats[f"opposite_above_{cut:.2f}"] = int((keep & (d.crop*d.aod < 0)).sum())
    return pd.Series(stats, name="value")


def event_svg(d):
    """A portable, self-contained chart with two independent scales."""
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 485" width="980" height="485">',
           '<title>Five paired November changes in Karnal</title>',
           '<rect width="980" height="485" fill="#f8f7f2"/>',
           '<g font-family="Arial, sans-serif" fill="#132e37">']
    def label(x, y, s, size=14, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}">{s}</text>')
    label(28, 42, "Karnal   /   Five November comparisons", 26, 700)
    label(28, 72, "End minus start. Each row is a different interval. The two scales have different units.", 15)
    for x, name in [(341,"Aerosol optical depth"), (755,"NDVI by land cover")]:
        label(x, 112, name, 17, 700, "middle")
        out.append(f'<path d="M{x} 127 V400" stroke="#728588"/>')
    palette = {"aod":"#41659c", "crop":"#007f71", "built":"#be662d", "tree":"#73549b"}
    for j, row in enumerate(d.itertuples()):
        y = 155+j*54
        label(28,y+5, f"{row.event}    {row.start:%d}-{row.end:%d %b %Y}",14,700)
        for k, (key, color) in enumerate(palette.items()):
            center, scale = (341, 123) if k == 0 else (755, 375)
            val = getattr(row, key)
            if not np.isfinite(val):
                continue
            yy = y if k == 0 else y+(k-2)*15
            width = abs(val)*scale
            x0 = center+min(0,val*scale)
            h = 18 if k == 0 else 10
            out.append(f'<rect x="{x0}" y="{yy-h/2}" width="{width}" height="{h}" fill="{color}"/>')
            label(center+val*scale+(5 if val>=0 else -5), yy+4, f"{val:+.3f}", 12, 400, "start" if val>=0 else "end")
    for j, (key,color) in enumerate(palette.items()):
        x = 32+j*183
        out.append(f'<rect x="{x}" y="418" width="12" height="12" fill="{color}"/>')
        label(x+19,430,["AOD at 550 nm","Cropland","Built-up","Tree cover"][j],14,700)
    label(28,463,"Sentinel-2  /  WorldCover 2020  /  MODIS MAIAC     •     Selected intervals only. C and D share 6 November 2025.",13)
    return "\n".join(out+["</g></svg>"])


def write_analysis(events, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    d, corr, ranks, sensitivity, summary = analyse(events)
    d.to_csv(out/"rates.csv", index=False)
    corr.to_csv(out/"pearson.csv")
    ranks.to_csv(out/"spearman.csv")
    sensitivity.to_csv(out/"sensitivity.csv", index=False)
    (out/"november.svg").write_text(event_svg(d), encoding="utf-8")
    pd.Series(summary).to_csv(out/"summary.csv", header=["value"])
    return summary


def reproduce(folder):
    folder = Path(folder)
    data = folder/"data"
    out = folder/"results"
    data.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    t = inputs()
    checks = audit(t)
    for name, content in CSV.items():
        (data/f"{name}.csv").write_text(content+"\n", encoding="utf-8")
    checks.to_csv(out/"checks.csv", index=False)
    for name, frame in zip(["rain", "sampling", "quality_cutoffs"], selection_tables(t)):
        frame.to_csv(out/f"{name}.csv", index=False)
    differences, scenarios = district_context(t)
    differences.to_csv(out/"district_differences.csv", index=False)
    scenarios.to_csv(out/"district_scenarios.csv", index=False)
    diagnostics(t).to_csv(out/"diagnostics.csv")
    summary = write_analysis(t["intervals"], out)
    print(f"{len(checks)} checks passed. Offline reconstruction from rounded aggregates.")
    print(pd.Series(summary).round(6).to_string())
    return summary



def live_refresh(folder, project, authenticate=False):
    """Optional refresh of the endpoint analysis. Requires an eligible EE project.
    Writes a separate directory so changed source versions never replace the snapshot.
    """
    import ee
    if authenticate:
        ee.Authenticate()
    ee.Initialize(project=project)
    out = Path(folder)/"live"
    out.mkdir(parents=True, exist_ok=True)
    region = ee.Geometry.Point([LON, LAT]).buffer(RADIUS)
    def collection(identifier):
        return ee.ImageCollection(identifier).filterBounds(region)
    sr = collection("COPERNICUS/S2_SR_HARMONIZED")
    cs = collection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    land = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
    modis = collection("MODIS/061/MCD19A2_GRANULES")
    grid = modis.first().select("Optical_Depth_055").projection()

    def optical(img):
        scl = img.select("SCL")
        ok = scl.gte(4).And(scl.lte(6)).And(img.select("cs_cdf").gte(0.60))
        ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
        ndmi = img.normalizedDifference(["B8", "B11"]).rename("ndmi")
        both = ndvi.mask().And(ndmi.mask())
        return ndvi.addBands(ndmi).toFloat().updateMask(ok.And(both))

    def aerosol(img):
        qa = img.select("AOD_QA")
        clear = qa.bitwiseAnd(7).eq(1)
        on_land = qa.rightShift(3).bitwiseAnd(3).eq(0)
        best = qa.rightShift(8).bitwiseAnd(15).eq(0)
        return (img.select("Optical_Depth_055").multiply(0.001).rename("aod")
                .toFloat().updateMask(clear.And(on_land).And(best)))

    def daily(day):
        end = ee.Date(day).advance(1, "day")
        s = sr.filterDate(day, end).linkCollection(cs, ["cs_cdf"]).map(optical)
        m = modis.filterDate(day, end).map(aerosol)
        # Keep bands, but never insert a zero measurement on a missing date.
        blank = ee.Image.constant(0).selfMask().toFloat().rename("aod")
        empty = ee.Image.constant([0, 0]).rename(["ndvi", "ndmi"]).toFloat().selfMask()
        opt = s.merge(ee.ImageCollection.fromImages([empty])).median()
        return opt, m.merge(ee.ImageCollection.fromImages([blank])).median()

    def valid(im):
        return im.mask().reduce(ee.Reducer.min()).unmask(0, False).gt(0)

    def pair(a, b, names):
        common = valid(a).And(valid(b))
        difference = b.subtract(a)
        base = common.multiply(100).rename("overlap")
        return (base.addBands(a.updateMask(common).rename([x+"_start" for x in names]))
                .addBands(b.updateMask(common).rename([x+"_end" for x in names]))
                .addBands(difference.updateMask(common)))

    events, details = [], []
    for row in inputs()["intervals"].itertuples():
        left, ma = daily(row.start)
        right, mb = daily(row.end)
        measurements = pair(left, right, ['ndvi', 'ndmi'])
        delta = measurements.select("ndvi")
        measurements = (measurements.addBands(delta.gt(0).multiply(100).rename("up_pct"))
                        .addBands(delta.lt(0).multiply(100).rename("down_pct")))
        optical_rows = []
        for label, code in zip(LAND, [40, 50, 10]):
            vals = measurements.updateMask(land.eq(code)).reduceRegion(
                reducer=ee.Reducer.mean(), geometry=region, crs="EPSG:32643",
                scale=20, maxPixels=1000000, tileScale=4)
            optical_rows.append(ee.Feature(None, vals).set({"land":label, "event":row.event}))
        stats = ee.FeatureCollection(optical_rows).getInfo()["features"]
        rec = {"event":row.event, "start":row.start, "end":row.end}
        for f in stats:
            vals = f["properties"]
            details.append(vals)
            rec[vals["land"]] = vals.get("ndvi", np.nan)
        aod = (pair(ma, mb, ['aod']).addBands(valid(ma).multiply(100).rename("coverage_start"))
               .addBands(valid(mb).multiply(100).rename("coverage_end")))
        air = aod.reduceRegion(reducer=ee.Reducer.mean(), geometry=region, crs=grid,
                               scale=grid.nominalScale(), maxPixels=1000000).getInfo()
        rec.update({k:air.get(k, np.nan) for k in
                    ["overlap","aod_start","aod_end","aod","coverage_start","coverage_end"]})
        events.append(rec)
        pd.DataFrame(events).to_csv(out/"intervals.csv", index=False)
        pd.DataFrame(details).to_csv(out/"matched_live.csv", index=False)
    fresh = pd.DataFrame(events)
    ref = inputs()["intervals"].set_index("event")
    (fresh.set_index("event")[FIELDS]-ref[FIELDS]).to_csv(out/"change_vs_snapshot.csv")
    return write_analysis(fresh, out)


def refresh_weather(folder):
    """Optional Open-Meteo weather refresh. The archive's default blend can change."""
    import json
    from urllib.parse import urlencode
    from urllib.request import urlopen
    start = "2019-12-19"
    end = "2026-11-30"
    params = dict(latitude=LAT, longitude=LON, start_date=start, end_date=end,
                  daily="temperature_2m_max,temperature_2m_min,precipitation_sum,et0_fao_evapotranspiration",
                  timezone="Asia/Kolkata")
    url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(params)
    with urlopen(url, timeout=90) as response:
        payload = json.load(response)
    wx = pd.DataFrame(payload["daily"])
    wx.index = pd.to_datetime(wx.pop("time"))
    wx = wx.reindex(pd.date_range(start, end))
    if wx.isna().any().any():
        raise ValueError("Incomplete weather response. No gap filling was applied.")
    wx["rain_14d"] = wx.precipitation_sum.rolling(14).sum()
    wx["tmax_14d"] = wx.temperature_2m_max.rolling(14).mean()
    out = Path(folder)/"live"
    out.mkdir(parents=True, exist_ok=True)
    wx.loc["2020":].to_csv(out/"weather_daily.csv", index_label="date")
    (out/"weather_metadata.json").write_text(json.dumps(
        {"query":params,"response":{k:v for k,v in payload.items() if k!="daily"}}, indent=2))
    return wx.loc["2020":]



def calendar_tables(scenes, weather):
    """Keep the full daily weather calendar and reproduce the first-pass join."""
    if not weather.index.is_unique or not isinstance(weather.index, pd.DatetimeIndex):
        raise ValueError("The weather calendar needs one row per date")
    scenes = scenes.copy()
    scenes["date"] = pd.to_datetime(scenes["date"])
    scenes["cloud"] = pd.to_numeric(scenes["cloud"], errors="coerce")
    daily = weather.copy()
    daily["available"] = daily.index.isin(scenes.date)
    daily["min_cloud"] = scenes.groupby("date").cloud.min().reindex(daily.index)
    daily["passed"] = daily.min_cloud.lt(15)
    subset = scenes.loc[scenes.cloud.lt(15)].dropna(subset=["ndvi"])
    means = subset.groupby("date")[["ndvi", "ndmi"]].mean()
    daily["retained"] = daily.index.isin(means.index)
    daily["wet"] = daily.precipitation_sum.ge(1)
    master = means.join(weather, how="left", validate="one_to_one")
    limits = inputs()["thresholds"].cloud_limit_pct
    rows = []
    for cutoff in limits:
        take = daily.min_cloud.lt(cutoff)
        rows.append((cutoff, int(take.sum()), int((take & daily.wet).sum())))
    threshold = pd.DataFrame(rows, columns=["cloud_limit_pct", "dates", "wet_dates"])
    metrics = weather[["temperature_2m_max", "temperature_2m_min", "precipitation_sum",
                       "et0_fao_evapotranspiration"]].copy()
    metrics["wet_pct"] = daily.wet * 100
    expected = metrics.groupby(metrics.index.to_period("M")).transform("mean")
    take = daily.retained
    bias = pd.DataFrame({"all_days": metrics.mean(), "selected": metrics[take].mean(),
                         "others": metrics[~take].mean(), "month_matched": expected[take].mean()})
    return daily, master, threshold, bias


def refresh_calendar(folder, project, weather, authenticate=False):
    """Optional, slower historical baseline. Monthly batches limit simultaneous reducers."""
    import ee
    if authenticate:
        ee.Authenticate()
    ee.Initialize(project=project)
    region = ee.Geometry.Point([LON, LAT]).buffer(RADIUS)
    images = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
    out = Path(folder)/"live"
    out.mkdir(parents=True, exist_ok=True)

    def scene(item):
        im = ee.Image(item)
        cloud = im.get("CLOUDY_PIXEL_PERCENTAGE")
        pair = im.normalizedDifference(["B8", "B4"]).rename("ndvi").addBands(
            im.normalizedDifference(["B8", "B11"]).rename("ndmi"))
        stats = pair.reduceRegion(reducer=ee.Reducer.mean(), geometry=region, scale=30,
                                  maxPixels=1000000, tileScale=4)
        take = ee.Algorithms.If(ee.Algorithms.IsEqual(cloud, None), False, ee.Number(cloud).lt(15))
        values = ee.Dictionary(ee.Algorithms.If(take, stats, ee.Dictionary({})))
        return ee.Feature(None, values).set({"image_id": im.get("system:index"),
                    "date": im.date().format("yyyy-MM-dd"), "cloud": cloud,
                    "tile": im.get("MGRS_TILE")})

    records = []
    for start in pd.date_range("2020-01-01", "2026-11-01", freq="MS"):
        end = start + pd.offsets.MonthBegin(1)
        batch = images.filterDate(str(start.date()), str(end.date()))
        # An empty month is allowed. toList requires a positive maximum.
        rows = ee.FeatureCollection(batch.toList(batch.size().max(1)).map(scene)).getInfo()
        records.extend(f["properties"] for f in rows["features"])
        if start.month == 11:
            print("Calendar through", end.date(), "(exclusive)", len(records), "scenes")
    if not records:
        raise ValueError("No images returned. Check the project and collection.")
    scenes = pd.DataFrame(records).reindex(columns=["image_id","date","tile","cloud","ndvi","ndmi"])
    scenes.to_csv(out/"scene_log.csv", index=False)
    daily, master, threshold, bias = calendar_tables(scenes, weather)
    daily.to_csv(out/"calendar.csv", index_label="date")
    master.to_csv(out/"first_pass_master.csv", index_label="date")
    threshold.to_csv(out/"thresholds.csv", index=False)
    bias.to_csv(out/"bias.csv", index_label="metric")
    print(len(daily), "calendar days,", len(master), "dates in the first-pass table")
    return daily, master, threshold, bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="karnal_run", help="New output folder")
    parser.add_argument("--weather", action="store_true", help="Refresh daily weather")
    parser.add_argument("--live", action="store_true", help="Refresh Earth Engine endpoints")
    parser.add_argument("--calendar", action="store_true", help="Rebuild weather and first-pass imagery by month")
    parser.add_argument("--project", help="Registered Google Earth Engine project ID")
    parser.add_argument("--authenticate", action="store_true", help="Start EE authentication")
    args = parser.parse_args()
    if (args.live or args.calendar) and not args.project:
        parser.error("--calendar and --live each require --project")
    reproduce(args.out)
    if args.weather or args.calendar:
        weather = refresh_weather(args.out)
    if args.calendar:
        refresh_calendar(args.out, args.project, weather, args.authenticate)
    if args.live:
        print(live_refresh(args.out, args.project, args.authenticate and not args.calendar))


if __name__ == "__main__":
    main()
