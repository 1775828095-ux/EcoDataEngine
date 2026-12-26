"""Draw only common full station-days, never pair unlike observation windows."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from . import air5_verify as verify
else:
    import air5_verify as verify


def draw(folder):
    summary = verify.validate(folder)
    byday = pd.read_csv(folder/"station.csv", dtype={"window":str})
    v = byday.pivot(index=["window","site"], columns="model",values=["rmse","peak_ae"]).dropna()
    summary = summary[(summary.window=="2019") & (summary["sample"]=="common")].set_index("model")
    if len(v)!=12 or not summary.station_days.eq(12).all():
        raise ValueError("Review the locked panel before regenerating the plot")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC",
                          "SimHei","DejaVu Sans"],"axes.unicode_minus":False})
    colors=("#126957","#be572a")
    fig=plt.figure(figsize=(11.8,7.5),dpi=145,facecolor="white")
    fig.text(.045,.925,"同一批站日，逐时误差和峰值误差的排序不同",weight="bold",fontsize=19,color="#132f42")
    fig.text(.046,.865,"得州 2019 年臭氧   /   7 个站、12 个完整站日，共 288 个站时   /   官方历史模拟结果",fontsize=11,color="#475e71")
    names=["CAMx 7.20","CMAQ 5.3.2"]
    models=["CAMx_720","CMAQ_532"]
    y=np.arange(len(v))
    for pos, (metric, title) in enumerate([("rmse","逐时浓度 RMSE"), ("peak_ae","峰值浓度绝对误差")]):
        ax=fig.add_axes([.195+pos*.403,.167,.356,.548])
        ax.spines[:].set_visible(False)
        ax.set_ylim(len(y)-.4,-.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{int(w[4:])} 月   {s}" for w,s in v.index] if not pos else [],fontsize=9)
        ax.tick_params(length=0,pad=7,colors="#385265")
        ax.xaxis.grid(color="#e5ebef")
        ax.set_axisbelow(True)
        ax.set_xlim(0,5*np.ceil((v[metric].values.max()+1)/5))
        ax.set_xticks(np.arange(0,ax.get_xlim()[1]+.01,5))
        ax.set_xlabel("ppb",color="#40576b",size=10)
        ax.text(0,1.16,title,transform=ax.transAxes,fontsize=13,weight="bold",color="#132f42")
        for a,b in zip(y[1:],y[:-1]):
            if v.index[a][0]!=v.index[b][0]:
                ax.axhline(a-.5,color="#bdcbd3",lw=.9)
        ax.hlines(y,v[metric][models[0]],v[metric][models[1]],lw=1.7,color="#b4c6ca")
        for i,m in enumerate(models):
            ax.scatter(v[metric][m],y,s=45,marker="o" if not i else "D",zorder=3,
                       facecolor=colors[i],edgecolor="white",linewidth=.7)
            ax.scatter([.014+.486*i],[1.077],s=40,marker="o" if not i else "D",
                       color=colors[i],transform=ax.transAxes,clip_on=False)
            ax.text(.047+.486*i,1.077,names[i]+"  "+format(summary.loc[m,metric],".2f"),
                    ha="left",va="center",color=colors[i],weight="bold",fontsize=10,transform=ax.transAxes)
    fig.text(.046,.035,"每行对应一个站日。标记越靠左，误差越小。图例为合并指标。三个日期共用部分站点，不能据此判断融合增益。",fontsize=10,color="#475e71")
    fig.savefig(folder/"ozone.png",metadata={"Title":"2019 Texas ozone / paired site-days"})
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    draw(cli.parse_args().folder)
