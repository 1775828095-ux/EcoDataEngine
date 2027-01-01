"""Annual WRF paired changes by case. Separate three retrospective diagnostics from the 30."""
from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

if __package__:
    from . import wrf_round3_audit as review
else:
    import wrf_round3_audit as review


def comparisons(folder):
    """Merge exclusively by original cycle and station panel. Preserve partial coverage."""
    here = review.run.OLD.DOC
    other = here.parent/"followup"
    raw = [p for prefix in ("trial","trial_extra","expand")
           for p in review.published.read(here,prefix,"metrics") if p["qc"]=="passed"]
    raw += [p for p in review.read(folder/"expand_metrics.csv") if p["qc"]=="passed"]
    supplementary = [dict(r,cycle=r["case"]) for r in review.read(other/"new_metrics.csv")]
    supplementary += review.read(folder/"extra_metrics.csv")
    pairs = [dict(p,qc="passed") for p in review.read(other/"new_pairs.csv")]
    pairs += review.read(folder/"extra_pairs.csv")
    master = {(p["cycle"],p["arm"]):p for p in raw}
    extras = {(p["cycle"],p["arm"]):p for p in supplementary}
    if len(master)!=len(raw) or len(extras)!=len(supplementary) or master.keys()!=extras.keys():
        raise ValueError("changed weather periods or duplicate records")
    days = sorted({day for day,arm in master})
    rows = []
    for day in days:
        role = master[day,"single"]["role"]
        extra = [extras[day,k] for k in review.ARMS]
        review.transfer_scores(day,[p for p in pairs if p["cycle"]==day],extra)
        if any(r["role"]!=role for r in extra):
            raise ValueError("changed transfer case classification")
        for arm in ("platform","trial"):
            for ref in ("single","fixed"):
                row = dict(cycle=day,role=role,arm=arm,reference=ref,
                           primary_sites=master[day,arm]["paired"],extra_sites=extras[day,arm]["paired"],
                           buoys=master[day,arm]["buoys"])
                for key, panel, metric in (
                        ("sst_K", master, "K"), ("primary_C", master, "C"), ("extra_C", extras, "C"),
                        ("primary_m_s", master, "m_s"), ("extra_m_s", extras, "m_s")):
                    values = (panel[day,k]["rmse_"+metric] for k in (arm,ref))
                    row[key] = review.scores.delta(*values)
                rows.append(row)
    return rows


def plot(rows, output, preview=None):
    """Fixed role/date order and exact deltas avoid sorting by a favorable metric."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    chosen = sorted([r for r in rows if r["arm"]=="trial" and r["reference"]=="single"],
                    key=lambda r:(r["role"]!="new_weather_process",r["cycle"]))
    control = {r["cycle"]:r for r in rows if r["arm"]=="platform" and r["reference"]=="fixed"}
    if any(Decimal(r[k])!=0 for r in rows if r["arm"]=="platform" and r["reference"]=="single"
           for k in ("sst_K","primary_C","extra_C","primary_m_s","extra_m_s")):
        raise ValueError("default did not match GFS")
    slate, secondary = "#182e41","#496071"
    y = 0
    positions = []
    groups = []
    for r in chosen:
        name = "Historical diagnostic" if r["role"]=="paired_diagnostic" else r["cycle"][:4]+" predeclared"
        if not groups or groups[-1][0]!=name:
            groups.append((name,y))
            y += 1.2
        positions.append(y)
        y += 1
    height = y+7.1
    fig = plt.figure(figsize=(12.8, height*.304), facecolor="white")
    ax = fig.add_axes([.027, .019, .955, .963], xlim=(0,13.22), ylim=(height,0))
    ax.axis("off")

    def label(x, yy, text, size=9, color=slate, bold=False, align="left", family="DejaVu Sans"):
        ax.text(x,yy,text,fontsize=size,color=color,ha=align,va="center",
                fontweight="bold" if bold else "normal",fontfamily=family)

    label(.02,.60,"Coastal WRF   /   Changes in RMSE at each initialization",17,bold=True)
    label(.02,1.55,"The delivered forecast matched GFS throughout. The trial was never adopted.  "
          "Each row represents one forecast, irrespective of the number of stations.",9.3,secondary)
    for start, title in ((2.45,"Delivered minus 50:50"),(7.85,"Trial minus GFS")):
        label(start+2.6,2.8,title,11.5,bold=True,align="center")
        for i,heading in enumerate(("SST (K)","Air (°C)","Air (°C)","Wind (m/s)","Wind (m/s)")):
            x = start+(i+.5)*1.04
            label(x,3.74,heading,9,bold=True,align="center")
            label(x,4.45,("Buoys","Original","Transfer","Original","Transfer")[i],8,secondary,align="center")
    label(.02,3.74,"UTC date",9,bold=True)
    label(.02,4.45,"00 UTC",8,secondary)
    label(1.97,3.74,"Sites",9,bold=True,align="center")
    label(1.97,4.45,"O / T",8,secondary,align="center")
    for name,start in groups:
        ax.add_patch(Rectangle((.0,5.05+start),13.05,1.03,fc="#e6edf1",lw=0))
        label(.08,5.58+start,name,9.5,bold=True)
    for r, yy in zip(chosen,positions,strict=True):
        day = r["cycle"]
        cy = 5.58+yy
        label(.02,cy,f"{day[:4]}-{day[4:6]}-{day[6:]}",9.1)
        label(1.97,cy,r["primary_sites"]+" / "+r["extra_sites"],8.4,secondary,align="center")
        for start,row in ((2.45,control[day]),(7.85,r)):
            for i,k in enumerate(("sst_K","primary_C","extra_C","primary_m_s","extra_m_s")):
                value = Decimal(row[k])
                bg, fg = (("#d9f1e9","#035e54") if value < 0 else
                          ("#fce8db","#923b17") if value > 0 else ("#eff2f5",secondary))
                x = start+i*1.04
                ax.add_patch(Rectangle((x,cy-.45),1.014,.9,fc=bg,lw=0))
                label(x+.5,cy,f"{value:+.5f}" if value else "0.00000",8.6,fg,
                      align="center",family="DejaVu Sans Mono")
    for x,bg,fg,caption in ((.02,"#d9f1e9","#035e54","Lower error"),
                             (1.85,"#fce8db","#923b17","Higher error"),
                             (3.73,"#eff2f5",secondary,"No change")):
        ax.add_patch(Rectangle((x,height-.91),.28,.5,fc=bg,lw=0))
        label(x+.36,height-.66,caption,8.5,fg)
    label(5.55,height-.66,"Initial SST at buoys. Air at 2 m and wind at 10 m after 3 hours.   O / T = original / transfer.",8.4,secondary)
    if preview:
        fig.savefig(preview, dpi=96)
    review.scores.save_svg(fig,output)


def build(folder, preview=None, native=None):
    rows = comparisons(folder)
    wa = review.wa
    wa.write_rows(folder/"changes.csv",rows)
    plot(rows,folder/"changes.svg",preview)
    if native:
        runs = review.load(folder/"expand_runs.json")
        stations = review.read(folder/"expand_pairs.csv")
        for day, info in list(runs.items())[1:]:
            target = folder/f"fields_{day}.svg"
            review.scores.plot_fields(native,day,stations,info,target)
            title = f"W23_{day[4:]}"
            updated = review.run.replace_once(target.read_text("utf8"), title, title.replace("W23","W24"))
            target.write_text(updated,encoding="utf8",newline="\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--preview",type=Path)
    parser.add_argument("--native-root",type=Path,help="render the two additional field panels")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--partial",action="store_true")
    opts = parser.parse_args()
    review.validate(opts.folder, partial=opts.partial)
    if opts.check:
        review.equal_rows(opts.folder,"changes",comparisons(opts.folder))
    else:
        build(opts.folder, opts.preview, opts.native_root)
