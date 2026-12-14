"""A self-contained plot of real optimization steps, separate from forecast evaluation."""
from math import ceil
from statistics import mean
from .paths import RUN
from V3.common import read

def build():
    path=RUN/'fit'
    steps=read(path/'steps.json')
    before,after=[read(path/(k+'.json')) for k in ('before','after')]
    assert [r['step'] for r in steps]==list(range(1,65))
    assert len(before)==len(after)==16 and [r['key'] for r in before]==[r['key'] for r in after]
    loss=[r['loss'] for r in steps]
    rolling=[mean(loss[max(0,i-7):i+1]) for i in range(64)]
    change=[b['mae']-a['mae'] for a,b in zip(before,after)]
    hi=ceil(max(loss)*10)/10
    bound=max(.05,ceil(max(map(abs,change))*20)/20)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="492" viewBox="0 0 1150 492">',
         '<rect width="1150" height="492" rx="12" fill="#101923"/>',
         '<g font-family="Noto Sans CJK SC,system-ui,sans-serif" font-size="15" fill="#c8d2df">']
    def text(x,y,content,size=15,color='#c8d2df',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{content}</text>')
    def line(x,y,X,Y,color='#2f4051'):
        svg.append(f'<path d="M{x} {y}L{X} {Y}" fill="none" stroke="{color}"/>')
    text(32,40,'相机条件微调　·　64 次参数更新',23,'#f1f6fb')
    text(1112,40,'开发组平均色差　%.3f → %.3f'%(mean(v['mae'] for v in before),mean(v['mae'] for v in after)),18,'#69e2cb','end')
    text(32,85,'训练总损失 ↓　无单位',17)
    text(344,85,'单窗',15,'#9aaed0')
    text(402,85,'最近最多 8 窗的均值',15,'#69e2cb')
    text(610,85,'开发组色差变化　微调后减去微调前',17)
    for start,stop,low,high in [(80,550,0,hi),(668,1114,-bound,bound)]:
        for i in range(5):
            v=low+i*(high-low)/4
            y=352-60*i
            line(start,y,stop,y,'#8294a8' if not v else '#2f4051')
            text(start-10,y+5,'%.2f'%v,14,anchor='end')
    for seq,color,sw in [(loss,'#93a6cc',1.7),(rolling,'#69e2cb',3)]:
        points=' '.join('%.2f,%.2f'%(80+470*i/63,352-v*240/hi) for i,v in enumerate(seq))
        svg.append(f'<polyline points="{points}" stroke-width="{sw}" fill="none" stroke-linejoin="round" stroke="{color}"/>')
    for i in [1,16,32,48,64]: text(80+470*(i-1)/63,377,str(i),14,anchor='middle')
    for i,v in enumerate(change):
        x=669+27.8*i
        y=232-120*v/bound
        c='#69e2cb' if v<0 else '#f3ad76'
        svg.append(f'<rect x="{x}" y="{min(y,232)}" width="20" height="{abs(y-232)}" rx="2" fill="{c}"/>')
        text(x+10,377,before[i]['key'][-2:],12,anchor='middle')
    text(314,402,'训练步数',14,anchor='middle')
    text(891,402,'开发窗口编号　·　绿色表示色差降低',14,anchor='middle')
    text(32,443,'左图每步使用不同录像，单看曲线起伏无法判断泛化。右图比较同一窗口的未来 8 帧。',16,'#eef5fc')
    text(32,473,'来源为 comma2k19 训练记录和 16 个开发窗口。色差按窗口等权统计，量程为 0 到 255。',14)
    svg.append('</g></svg>')
    return ''.join(svg)

if __name__=='__main__':
    (RUN/'fit/learning.svg').write_text(build())
