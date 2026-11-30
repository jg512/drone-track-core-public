import sys
MODE=sys.argv[1]  # 'widget' or 'repo'
ROWS=[('Camera frame','grey, any size','Resize + stabilise','480 px, sway correction','Frame history','t, t−2, t−4 aligned','cam'),
('Frame history','3 aligned frames','Motion × contrast','min frame diff × top-hat','Score map','one value per pixel','cam'),
('Score map','per pixel','Threshold + budgets','local k·σ, 4×4 grid, 30 max','Candidates','≤30 points + size','cam'),
('Candidates','points + crops','Tiny CNN, 140 KB','3 frames + 2 diffs, 24×24','Detections','pixel, score, size','cam'),
('Detections','all cameras, any order','3D tracker (EKF)','match, triangulate, 15 Hz','Tracks','ID, xyz, speed, σ','obj'),
('Track history','per camera view','Classifier + SPRT','36 features, boosted trees','Evidence','log-odds over time','obj'),
('3D state','height, velocity','Physics rules','ground, ball, balloon, sky','Nuisance label','with the reason','obj'),
('Evidence + labels','per track','Alarm levels','WATCH 9:1, alarm 99:1','Level + why','operator, turret','out')]
HEX={'gray':('#F1EFE8','#5F5E5A','#444441','#5F5E5A'),'teal':('#E1F5EE','#0F6E56','#085041','#0F6E56'),
     'purple':('#EEEDFE','#534AB7','#3C3489','#534AB7'),'coral':('#FAECE7','#993C1D','#712B13','#993C1D')}
RAMP={'cam':'teal','obj':'purple','out':'coral'}
F="font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
def box(x,y,w,h,ramp,t1,t2,click=None):
    if MODE=='widget':
        oc=f' onclick="sendPrompt(\'{click}\')"' if click else ''
        return (f'<g class="node c-{ramp}"{oc}><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" stroke-width="0.5"/>'
                f'<text class="th" x="{x+w/2}" y="{y+19}" text-anchor="middle" dominant-baseline="central">{t1}</text>'
                f'<text class="ts" x="{x+w/2}" y="{y+38}" text-anchor="middle" dominant-baseline="central">{t2}</text></g>')
    f,s,t,st=HEX[ramp]
    return (f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{f}' stroke='{s}' stroke-width='1'/>"
            f"<text x='{x+w/2}' y='{y+19}' text-anchor='middle' dominant-baseline='central' font-size='14' font-weight='600' fill='{t}' {F}>{t1}</text>"
            f"<text x='{x+w/2}' y='{y+38}' text-anchor='middle' dominant-baseline='central' font-size='12' fill='{st}' {F}>{t2}</text>")
def line(x1,y1,x2,y2,dash=False):
    d=' stroke-dasharray="4 3"' if dash else ''
    if MODE=='widget': return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="arr" marker-end="url(#arrow)"{d}/>'
    return f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='#73726c' stroke-width='1.2' marker-end='url(#a)'{d.replace(chr(34),chr(39))}/>"
def path(d,dash=False):
    dd=' stroke-dasharray="4 3"' if dash else ''
    if MODE=='widget': return f'<path d="{d}" fill="none" class="arr" marker-end="url(#arrow)"{dd}/>'
    return f"<path d='{d}' fill='none' stroke='#73726c' stroke-width='1.2' marker-end='url(#a)'{dd.replace(chr(34),chr(39))}/>"
def text(x,y,s,anchor='start'):
    if MODE=='widget': return f'<text class="ts" x="{x}" y="{y}" text-anchor="{anchor}">{s}</text>'
    return f"<text x='{x}' y='{y}' text-anchor='{anchor}' font-size='12' fill='#5F5E5A' {F}>{s}</text>"
IX,IW,AX,AW,OX,OW,H,G,Y0=30,150,215,250,500,150,56,22,20
out=[]
for r,(it,isub,at,asub,ot,osub,kind) in enumerate(ROWS):
    y=Y0+r*(H+G); ramp=RAMP[kind]
    out+= [box(IX,y,IW,H,'gray',it,isub), box(AX,y,AW,H,ramp,at,asub,f'Explain the {at} step: inputs, algorithm, outputs, and why'), box(OX,y,OW,H,'gray',ot,osub)]
    out+= [line(IX+IW+2,y+H/2,AX-3,y+H/2), line(AX+AW+2,y+H/2,OX-3,y+H/2)]
# cue feedback: from tracker (row 4) left side up to candidate threshold row 2
y4=Y0+4*(H+G)+H/2; y3=Y0+3*(H+G)
out.append(path(f'M {AX+AW/2-60} {Y0+4*(H+G)} L {AX+AW/2-60} {y3+H+2}',dash=True))
out.append(text(AX+AW/2-52, Y0+4*(H+G)-6, 'cue: predicted search areas'))
yl=Y0+len(ROWS)*(H+G)+10
leg=[('teal','per camera, every frame'),('purple','per tracked object, all cameras'),('coral','what the operator gets'),('gray','data in / out')]
for k,(ramp,lab) in enumerate(leg):
    x=30+(k%2)*300; yl_=yl+(k//2)*22
    if MODE=='widget': out.append(f'<rect class="c-{ramp}" x="{x}" y="{yl_}" width="14" height="14" rx="3" stroke-width="0.5"/>')
    else:
        f,s,_,_=HEX[ramp]; out.append(f"<rect x='{x}' y='{yl_}' width='14' height='14' rx='3' fill='{f}' stroke='{s}'/>")
    out.append(text(x+20,yl_+11,lab))
Hh=yl+60
if MODE=='widget':
    head=(f'<svg width="100%" viewBox="0 0 680 {Hh}" role="img"><title>dronetrack detailed architecture</title>'
          '<desc>Eight stages, each with its input, algorithm and output, from camera frame to alarm level, plus the cue loop from the tracker back to the detector.</desc>'
          '<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')
else:
    head=(f"<svg xmlns='http://www.w3.org/2000/svg' width='680' height='{Hh}' viewBox='0 0 680 {Hh}'>"
          "<defs><marker id='a' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto-start-reverse'><path d='M2 1L8 5L2 9' fill='none' stroke='#73726c' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'/></marker></defs>"
          f"<rect width='680' height='{Hh}' fill='#ffffff'/>")
print(head+''.join(out)+'</svg>')
