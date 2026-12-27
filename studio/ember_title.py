"""A black title background with sparse wind-blown embers and exact lettering."""
import math
import random
from PIL import Image, ImageDraw, ImageFilter, ImageChops


def smooth(t):
    t=min(1,max(0,t))
    return t*t*(3-2*t)


def ink_spray(size,n,count,bounds=None):
    """An optional 24 fps brush splash. One impact, then the drops stay on the card."""
    w,h=size
    left,top,right,bottom=bounds or (w*.172,h*.195,w*.828,h*.805)
    ink=Image.new("L",(w,h))
    if n<6:
        return ink
    rng=random.Random(414)
    pen=ImageDraw.Draw(ink)
    unit=(right-left)/672
    # Disperse outward from two terminal strokes, leaving the counters open.
    for ax,ay,axis,total in [(right-53*unit,top+101*unit,-.54,92),
                             (left+59*unit,bottom-120*unit,2.68,64)]:
        for j in range(total):
            angle=rng.gauss(axis,.36 if j%3 else .83)
            distance=(12+190*rng.random()**1.9)*unit
            r=(.45+4.2*rng.random()**5)*unit*(1.3 if distance<90*unit else .8)
            if j in (0,1,2):
                distance=(32+23*j)*unit
                r=(10-2*j)*unit
                angle=axis+(j-1)*.2
            arrival=smooth((n-6-j%4)/(4+distance/(32*unit)))
            if not arrival:
                continue
            dx,dy=math.cos(angle),math.sin(angle)
            x=ax+dx*distance*arrival
            y=ay+dy*distance*arrival+unit*arrival**2*(j%11)
            color=round((160+j%12*8)*smooth((count-1-n)/14)*min(1,arrival*3))
            length=1+(j%5==0)*1.65+(1-arrival)*2.2
            outline=[]
            for k in range(24):
                a=k*math.tau/24
                radius=r*(1+.13*math.sin(5*a+j)+.08*math.cos(9*a))
                u,v=radius*length*math.cos(a),radius*math.sin(a)
                outline.append((x+dx*u-dy*v,y+dy*u+dx*v))
            pen.polygon(outline,fill=color)
    return ink.filter(ImageFilter.GaussianBlur(max(.32,.45*unit)))


def brush_impact(frame,n,count,bounds=None,placement="right"):
    """Throw vermilion and rice-white ink from opposing stroke ends at 24 fps."""
    if n<7 or n>=count-1:
        return frame
    w,h=frame.size
    x0,y0,x1,y1=bounds or (w*.172,h*.195,w*.828,h*.805)
    unit=(x1-x0)/1260
    result=frame.copy()
    # Uneven cores, fine radial jets and separate round droplets. No camera shake.
    for left in (True,False):
        red=placement=="both" or left==(placement=="left")
        rng=random.Random(1307 if left else 1291)
        start=10 if red else 7
        base=2.65 if left else -.51
        cx,cy=(x0+65*unit,y1-182*unit) if left else (x1-108*unit,y0+125*unit)
        density=1.04 if red else .94
        ink=Image.new("L",frame.size)
        draw=ImageDraw.Draw(ink)
        for i in range(156 if red else 79):
            a=rng.gauss(base,.48) if i%3 else rng.uniform(0,math.tau)
            radius=(1.1+10*rng.random()**6)*density
            dist=(18+345*rng.random()**1.85)*density
            if i<6:
                radius=(35,21,12,13,8,7)[i]*density
                dist=(0,21,89,118,57,174)[i]*density
                a=base+rng.uniform(-.38,.38)
            t=smooth((n-start-i%3)/(3+dist/48))
            reach=dist*t
            radius*=min(1,t*3)
            d,e=math.cos(a),math.sin(a)
            x=cx+unit*d*reach
            y=cy+unit*(e*reach+6*t*t)
            power=rng.randint(184,254)
            length=1.2+(.15 if i%7 else 1.8)+1.9*(1-t)
            if i<2:
                length=1.45
            if i%8==0 and i and 10<reach<180:
                draw.polygon([(cx-3*e*unit,cy+3*d*unit),(x,y),(cx+3*e*unit,cy-3*d*unit)],fill=power)
            points=[]
            for j in range(48):
                b=j*math.tau/48
                r=unit*radius*(1+.16*math.sin(5*b+i)+rng.uniform(-.19,.19))
                u,v=length*r*math.cos(b),r*math.sin(b)
                points.append((x+d*u-e*v,y+e*u+d*v))
            if t:
                draw.polygon(points,fill=power)
        ink=ink.filter(ImageFilter.GaussianBlur(max(.32,unit*.7)))
        fade=smooth((count-1-n)/14)
        result.paste((137,9,17) if red else (248,246,232),mask=ink.point(lambda x:round(x*fade)))
    return result


def render(layer,directory,count,flash=True,splash=False):
    """24 fps, fixed seed for reproducible reviews. Each ember follows a continuous path."""
    w,h=layer.size
    rng=random.Random(1782)
    sparks=[]
    for i in range(max(55,round(count*1.45))):
        depth=rng.uniform(.32,1.42)
        x=rng.uniform(-.03,1.04)
        if .22<x<.77 and i%4:
            x=rng.choice([rng.uniform(.78,1.05),rng.uniform(-.05,.18)])
        sparks.append((x*w,rng.uniform(.26,1.21)*h,rng.uniform(-2,count/24),rng.uniform(.75,2.9),
                       depth,rng.uniform(0,math.tau),rng.uniform(.6,1.5)))
    glyph=layer.getchannel("A")
    directory.mkdir(exist_ok=True)
    for n in range(count):
        t=n/24
        fade=smooth((count-1-n)/14)
        fire=Image.new("RGB",(w*2,h*2))
        pen=ImageDraw.Draw(fire)
        for x0,y0,birth,life,depth,phase,speed in sparks:
            age=t-birth
            if not 0<age<life:
                continue
            power=math.sin(math.pi*age/life)**.65*(.72+.28*math.sin(11*t+phase))*fade
            if power<.035:
                continue
            rise=h*.245*depth*speed
            sway=phase+age*2.3
            x=x0+rise*(-.22*age+.085*math.sin(sway))
            y=y0-rise*(age-.065*age*age)
            dx=rise*(-.22+.195*math.cos(sway))
            dy=rise*(-1+.13*age)
            tail=.025*depth
            k=min(1,power*(.37+depth*.84))
            color=(int(k*255),int(k**1.5*167),int(k*k*80))
            pen.line((2*x,2*y,2*(x-dx*tail),2*(y-dy*tail)),fill=color,width=max(1,round(2.8*depth*h/576)))
        fire=fire.resize((w,h),Image.Resampling.LANCZOS)
        glow=fire.filter(ImageFilter.GaussianBlur(max(1,h/190)))
        fire=ImageChops.add(fire,ImageChops.add(glow,glow))
        if flash and n<14:
            strength=math.exp(-n/2.0)
            fire=ImageChops.add(fire,Image.new("RGB",(w,h),tuple(round(x*strength) for x in (164,186,212))))
        opacity=fade*smooth((n+1-(3 if flash else 0))/7)
        if opacity>0:
            fire.paste((248,247,241),mask=glyph.point(lambda x:round(opacity*x)))
        if splash in ('right','left','both'):
            fire=brush_impact(fire,n,count,glyph.getbbox(),splash)
        elif splash:
            fire=ImageChops.lighter(fire,ink_spray((w,h),n,count,glyph.getbbox()).convert("RGB"))
        fire.save(directory/f"frame-{n:04}.png",compress_level=1)
