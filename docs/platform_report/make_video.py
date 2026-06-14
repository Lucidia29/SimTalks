# -*- coding: utf-8 -*-
"""Showcase 集锦视频生成：封面 + 案例1 真动画(overlay 标题数字) + 案例2/3/4 展示帧 + 收尾。
matplotlib 渲帧（中文 YaHei，配色同报告）→ ffmpeg 合成 1280x720 30fps h264。"""
import os, subprocess
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

BASE = r"C:/_Projects/SimTalks/main/docs/platform_report"
AST  = BASE + "/assets"
VID  = BASE + "/video"
SEG  = VID + "/seg"
os.makedirs(SEG, exist_ok=True)
FF = r"C:/Program Files/ZWSOFT/ZWSimDEM 2026/ffmpeg.EXE"

fp_bd  = fm.FontProperties(fname=r"C:/Windows/Fonts/msyhbd.ttc")
fp_rg  = fm.FontProperties(fname=r"C:/Windows/Fonts/msyh.ttc")
plt.rcParams["axes.unicode_minus"] = False

BG="#eef3f9"; PRI="#1d4f7c"; DARK="#16324f"; TXT="#2a3440"; SUB="#5b6b7d"; GOLD="#b9842b"; ACC="#dce9f6"
W,H,DPI = 1280,720,100

def canvas():
    fig=plt.figure(figsize=(W/DPI,H/DPI),dpi=DPI); fig.patch.set_facecolor(BG)
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.invert_yaxis(); ax.axis("off")
    return fig,ax

def t(ax,x,y,s,sz,fp=fp_bd,c=DARK,ha="left",va="baseline"):
    ax.text(x,y,s,fontsize=sz,fontproperties=fp,color=c,ha=ha,va=va)

def header_bar(ax,tag,title):
    ax.add_patch(Rectangle((0,0),W,86,color=PRI))
    t(ax,54,40,tag,15,fp_rg,"#cfe3f7",va="center")
    t(ax,54,64,title,25,fp_bd,"#ffffff",va="center")

def num_strip(ax,items,y0=628):
    ax.add_patch(Rectangle((0,y0),W,H-y0,color=PRI))
    n=len(items); seg=W/n
    for i,(big,small) in enumerate(items):
        cx=seg*i+seg/2
        t(ax,cx,y0+34,big,18,fp_bd,"#ffffff",ha="center",va="center")
        t(ax,cx,y0+64,small,12.5,fp_rg,"#bcd6ef",ha="center",va="center")
        if i: ax.plot([seg*i,seg*i],[y0+14,H-14],color="#3f6f9c",lw=1)

def place_img(ax,path,box,title=None):
    """box=(x0,y0,x1,y1) in px; fit image preserving aspect, centered."""
    im=mpimg.imread(path); ih,iw=im.shape[0],im.shape[1]
    x0,y0,x1,y1=box; bw,bh=x1-x0,y1-y0
    if title: bh-=30; y0+=30
    s=min(bw/iw,bh/ih); dw,dh=iw*s,ih*s
    ex0=x0+(bw-dw)/2; ey0=y0+(bh-dh)/2
    ax.imshow(im,extent=[ex0,ex0+dw,ey0+dh,ey0],zorder=5)
    if title: t(ax,x0+bw/2,y0-12,title,14,fp_bd,PRI,ha="center",va="center")

def save(fig,name):
    p=SEG+"/"+name; fig.savefig(p,dpi=DPI,facecolor=BG); plt.close(fig); return p

# ---------- 封面 ----------
def cover():
    fig,ax=canvas()
    ax.add_patch(Rectangle((0,0),W,H,color=BG))
    ax.add_patch(Rectangle((0,0),14,H,color=PRI))
    ax.add_patch(Rectangle((0,0),W,6,color=PRI))
    t(ax,80,150,"基于 NVIDIA Warp 的",30,fp_rg,SUB)
    t(ax,80,210,"Agent-native 多物理仿真平台",42,fp_bd,DARK)
    ax.plot([84,360],[238,238],color=GOLD,lw=3)
    t(ax,80,300,"以离散单元法（DEM）颗粒动力学为核心 · CPU/GPU 同源 · 位级确定 · 端到端可微",18,fp_rg,TXT)
    cards=[("①","螺旋输送","30 万颗粒 · 位级确定"),
           ("②","流化床","双向 CFD–DEM 动量闭合"),
           ("③","轮–颗粒地面","MBD+DEM terramechanics"),
           ("④","休止角反演","端到端可微标定")]
    x=80; cw=270; gap=18; y=380; ch=150
    for i,(n,nm,ds) in enumerate(cards):
        cx=x+i*(cw+gap)
        ax.add_patch(FancyBboxPatch((cx,y),cw,ch,boxstyle="round,pad=0,rounding_size=12",
                     fc="#ffffff",ec="#cfe0ef",lw=1.2))
        t(ax,cx+22,y+58,n,34,fp_bd,PRI,va="center")
        t(ax,cx+70,y+48,nm,20,fp_bd,DARK,va="center")
        t(ax,cx+22,y+104,ds,13.5,fp_rg,SUB,va="center")
    t(ax,80,610,"内部技术演示",15,fp_bd,PRI)
    t(ax,W-80,610,"2026-06-12",15,fp_rg,SUB,ha="right")
    ax.plot([80,W-80],[628,628],color="#c3d4e6",lw=1)
    t(ax,80,660,"四个端到端案例 · 全部在真实 GPU（RTX 4090 / 4090D）上完成",13.5,fp_rg,SUB)
    return save(fig,"cover.png")

# ---------- 案例1 背景框（真动画 overlay 在中间空白区）----------
def c1_bg():
    fig,ax=canvas()
    header_bar(ax,"案例一 · CASE 1","螺旋输送机 · 30 万颗粒 · GPU 全规模")
    # 中间留白区 y∈[110,612], 动画 overlay 在此
    ax.add_patch(Rectangle((0,86),W,612-86,color="#f2f7fc"))
    num_strip(ax,[("300,000 颗粒","多分散 lognormal PSD"),
                  ("max|Δx|=max|Δv|=0","GPU 双跑逐位一致"),
                  ("96–101M","particle-steps/s（单卡）"),
                  ("25→100 rpm","输送率 460→3138 g/s")])
    return save(fig,"c1_bg.png")

# ---------- 案例2 ----------
def c2():
    fig,ax=canvas()
    header_bar(ax,"案例二 · CASE 2","流化床 · 双向 CFD–DEM 的全局动量闭合")
    place_img(ax,AST+"/case2_dp_vs_us.png",(40,110,640,612),"压降–表观风速曲线")
    place_img(ax,AST+"/case2_states.png",(648,110,1248,612),"两态对比：固定床 → 流化")
    num_strip(ax,[("12,288 球","P2G/G2P 双向耦合"),
                  ("Umf = 22.5 mm/s","Ergun 拐点一致"),
                  ("平台 = 床浮重","Δp→75.7 Pa（偏差 +0.02%）"),
                  ("床膨胀 7.3→12.4 mm","压降+膨胀双证据")])
    return save(fig,"c2.png")

# ---------- 案例3 ----------
def c3():
    fig,ax=canvas()
    header_bar(ax,"案例三 · CASE 3","轮–颗粒地面交互 · MBD+DEM 双向力回馈")
    place_img(ax,AST+"/case3_curves.png",(40,110,650,612),"terramechanics 四联曲线")
    place_img(ax,AST+"/case3_panels.png",(658,110,1248,612),"轮在颗粒床面行进（多时刻）")
    num_strip(ax,[("11.3k 颗粒","R/r ≈ 17，RTX 4090D"),
                  ("DP/W −0.07→+0.21","自推进点 i ≈ 0.18"),
                  ("z ∝ W^0.62","落入 Bekker 砂土带"),
                  ("静载闭合 99–100%","四条经典趋势命中")])
    return save(fig,"c3.png")

# ---------- 案例4 ----------
def c4():
    fig,ax=canvas()
    header_bar(ax,"案例四 · CASE 4","休止角反演 · 端到端可微标定")
    place_img(ax,AST+"/case4a_calibration.png",(40,110,650,612),"目标休止角 → 梯度下降回收 μr")
    place_img(ax,AST+"/case4a_sensitivity.png",(658,110,1248,612),"单次反向传播的参数敏感度")
    num_strip(ax,[("wp.Tape 离散伴随","整段求解器可微"),
                  ("autodiff 3 步","回收 μr = 0.20"),
                  ("∂α/∂μr ≈ 27°","附带可辨识性谱"),
                  ("成本 O(K)","与参数维度无关")])
    return save(fig,"c4.png")

# ---------- 收尾 ----------
def outro():
    fig,ax=canvas()
    ax.add_patch(Rectangle((0,0),14,H,color=PRI))
    ax.add_patch(Rectangle((0,0),W,6,color=PRI))
    t(ax,80,130,"三项架构前提",36,fp_bd,DARK)
    ax.plot([84,300],[156,156],color=GOLD,lw=3)
    moats=[("位级确定性","atomic-free gather + 固定序归约；同算例双跑逐位一致，\nGPU 上 max|Δx|=max|Δv|=0——可复现、可调试、可微的地基"),
           ("多物理耦合","DEM 颗粒核 + FieldPlugin / Coupler 两类显式接口；\n流体、热、多体经 P2G/G2P 与 wrench 回馈双向耦合"),
           ("端到端可微","wp.Tape 反向自动微分纵贯全部物理 kernel；\n标定、反演、敏感性分析成为可调用的梯度原语")]
    y=210
    for nm,ds in moats:
        ax.add_patch(FancyBboxPatch((80,y),W-160,118,boxstyle="round,pad=0,rounding_size=10",
                     fc="#ffffff",ec="#cfe0ef",lw=1.2))
        ax.add_patch(Rectangle((80,y),7,118,color=PRI))
        t(ax,112,y+44,nm,22,fp_bd,PRI,va="center")
        for j,line in enumerate(ds.split("\n")):
            t(ax,360,y+40+j*30,line,14.5,fp_rg,TXT,va="center")
        y+=138
    t(ax,W/2,690,"定位：以确定性与可微性为架构前提、面向 agent 工作流的 DEM 核心多物理实验平台",
      13.5,fp_rg,SUB,ha="center")
    return save(fig,"outro.png")

# ---------- ffmpeg 合成 ----------
def still(png,out,dur,fade=0.4):
    vf=f"scale={W}:{H},fade=t=in:st=0:d={fade},fade=t=out:st={dur-fade}:d={fade},format=yuv420p"
    subprocess.run([FF,"-y","-loglevel","error","-loop","1","-i",png,"-t",str(dur),
                    "-r","30","-vf",vf,"-c:v","libx264","-crf","18","-preset","slow",
                    "-pix_fmt","yuv420p",out],check=True)

def c1_overlay(bg,anim,out,fade=0.4):
    # 真动画缩放到中间留白区(110..612 高502, 宽留边)→ 1004x418 居中 x, y=120
    dur=6.0
    fc=(f"[1:v]scale=1004:418[a];[0:v][a]overlay=(W-w)/2:130:shortest=1[v0];"
        f"[v0]fade=t=in:st=0:d={fade},fade=t=out:st={dur-fade}:d={fade},format=yuv420p[v]")
    subprocess.run([FF,"-y","-loglevel","error","-loop","1","-i",bg,"-i",anim,
                    "-filter_complex",fc,"-map","[v]","-t",str(dur),"-r","30",
                    "-c:v","libx264","-crf","18","-preset","slow","-pix_fmt","yuv420p",out],check=True)

def concat(segs,out):
    lst=VID+"/list.txt"
    with open(lst,"w") as f:
        for s in segs: f.write(f"file '{s}'\n")
    subprocess.run([FF,"-y","-loglevel","error","-f","concat","-safe","0","-i",lst,
                    "-c:v","libx264","-crf","18","-preset","slow","-pix_fmt","yuv420p","-r","30",out],check=True)

if __name__=="__main__":
    # 仅四个案例的结果（不含平台介绍/架构论述）
    print("渲染案例展示帧 ...")
    p_c1bg=c1_bg(); p_c2=c2(); p_c3=c3(); p_c4=c4()
    print("合成段 ...")
    s_c1=SEG+"/1c1.mp4";  c1_overlay(p_c1bg,AST+"/case1_screw_side.mp4",s_c1)
    s_c2=SEG+"/2c2.mp4";  still(p_c2,s_c2,7.5)
    s_c3=SEG+"/3c3.mp4";  still(p_c3,s_c3,7.5)
    s_c4=SEG+"/4c4.mp4";  still(p_c4,s_c4,7.5)
    print("拼接 ...")
    out=VID+"/simtalks_cases.mp4"
    concat([s_c1,s_c2,s_c3,s_c4],out)
    sz=os.path.getsize(out)/1e6
    print(f"DONE simtalks_cases.mp4  {sz:.1f} MB")
