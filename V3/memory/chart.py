"""Plot only logged training measurements. SVG with no remote resources."""
from .paths import RUN
from V3.common import read
import math

def draw():
    steps=read(RUN/'fit/steps.json')
    readout=read(RUN/'readout/steps.json')
    assert len(steps)==50 and len(readout)==120
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="458" viewBox="0 0 1350 458"><rect width="1350" height="458" rx="16" fill="#f6f9fb"/><g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    def text(x,y,label,size=16,color='#234251',anchor='start',bold=False):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{650 if bold else 400}" fill="{color}" text-anchor="{anchor}">{label}</text>')
    text(34,43,'训练记录    /    位置和朝向保持冻结',25,bold=True)
    for a,seq,title,color,key in [(66,steps,'相机适配器   ·   每步一个窗口','#077863','loss'),(739,readout,'补充特征门   ·   每步同一批训练特征','#7058ac','objective')]:
        text(a,89,title,19,color,bold=True)
        values=[v[key] for v in seq]
        if key=='loss':lo=0; hi=math.ceil(max(values)*10)/10
        else:lo=math.floor(min(values)*1000)/1000;hi=math.ceil(max(values)*1000)/1000
        for i in range(5):
            y=131+52*i
            line=f'<line x1="{a}" y1="{y}" x2="{a+550}" y2="{y}" stroke="#cfdee7"/>'
            parts.append(line)
            text(a-9,y+5,f'{hi-(hi-lo)*i/4:.{2 if key=="loss" else 4}f}',13,anchor='end')
        pts=[(a+j*550/(len(seq)-1),339-208*(v-lo)/(hi-lo)) for j,v in enumerate(values)]
        xy=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
        parts.append(f'<polyline points="{xy}" stroke-width="2.5" fill="none" stroke-linejoin="round" stroke="{color}"/>')
        for i,(x,y) in enumerate(pts):
            if key=='loss' or not i or i==len(pts)-1:
                parts.append(f'<circle cx="{x}" cy="{y}" r="3.6" stroke="{color}" stroke-width="1.5" fill="{"#fff" if seq[i].get("flip") else color}"/>')
        text(a,118,'损失值（无单位）',13)
        for t in [1]+[int(len(seq)*i/5) for i in range(1,6)]:text(pts[t-1][0],362,str(t),14,anchor='middle')
        text(a+275,389,'更新步数',15,anchor='middle')
    text(34,431,'来源为 fit/steps.json 和 readout/steps.json。左图空心点表示水平翻转增强。两图目标和纵轴不同，不能横向比较损失。',16)
    parts.append('</g></svg>')
    path=RUN/'fit/curves.svg'
    data=''.join(parts)
    if path.exists():assert path.read_text()==data
    else:path.write_text(data)

if __name__=='__main__':draw()
