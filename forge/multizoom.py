"""Phase 6. Rank spatial alternatives and more detailed views without reading ground truth."""
import math

from PIL import Image

from innerzoom import DETAIL, inside, predict, window


def views(size,ranked):
    w,h = size
    if max(w/DETAIL[0],h/DETAIL[1])<=1 and ranked[0][2]>=.20:
        return []
    primary = window(size,ranked[0])
    out = [("native",primary)]
    # Resample a smaller field of view for sub-cell controls. This is not a native pass.
    x,y,c = ranked[0]
    l = min(max(round(w*x)-336,0),max(0,w-672))
    t = min(max(round(h*y)-192,0),max(0,h-384))
    out.append(("detail",(l,t,l+672,t+384)))
    if c<.20 and max(w/DETAIL[0],h/DETAIL[1])>1:
        for point in ranked[1:]:
            if point[2]<c*.12:
                break
            alt = window(size,point)
            overlap = max(0,1344-abs(alt[0]-primary[0]))*max(0,768-abs(alt[1]-primary[1]))
            if overlap<=.5*math.prod(DETAIL):
                out.append(("alternate",alt))
                break
    return out


def proposal(kind,rect,size,ranked):
    l,t,r,b = rect
    w,h = size
    x,y,c = ranked[0]
    point = [(l+x*(r-l))/w,(t+y*(b-t))/h]
    nearby = sum(p for a,z,p in ranked if abs(a-x)<1.6/42 and abs(z-y)<1.6/24)
    return dict(kind=kind,xy=point,confidence=c,margin=1-ranked[1][2]/max(1e-9,c),
                nearby=nearby,edge=min(x,y,1-x,1-y),scale=(r-l)/DETAIL[0])


def candidates(net,image,label):
    screen = image.convert("RGB") if image.mode!="RGB" else image
    size = screen.size
    overview = screen.resize(DETAIL,Image.Resampling.LANCZOS)
    peaks = predict(net,[overview],[label],32)[0]
    points = [proposal("global",(0,0,*size),size,peaks)]
    crops = views(size,peaks)
    if crops:
        frames = [screen.crop(box).resize(DETAIL,Image.Resampling.LANCZOS) for _,box in crops]
        predictions = predict(net,frames,[label]*len(frames),32)
        for (kind,rect),ranks in zip(crops,predictions,strict=True):
            p = proposal(kind,rect,size,ranks)
            if inside(p["xy"],(0,0,1,1)):
                points.append(p)
    if not inside(points[0]["xy"],(0,0,1,1)):
        raise ValueError("Out-of-frame global proposal")
    return dict(size=list(size),crops=len(crops),points=points)


def features(item):
    points = item["points"]
    w,h = item["size"]
    zoom = max(-1,min(1.5,math.log2(max(w/1344,h/768))))
    x0,y0 = points[0]["xy"]
    rows = []
    for p in points:
        kind = p["kind"]
        x,y = p["xy"]
        d = math.hypot((x-x0)*42,(y-y0)*24)
        others = [(math.hypot((x-a["xy"][0])*w,(y-a["xy"][1])*h),a)
                  for a in points if a is not p]
        agree = sum(math.exp(-gap/18) for gap,_ in others)
        confidence = math.log(max(.001,p["confidence"]))
        flags = [float(kind==v) for v in ("global","native","detail","alternate")]
        rows.append([*flags,confidence,p["margin"],p["nearby"],float(p["edge"]<.02),
                     agree,min(d,3.),*(zoom*f for f in flags),
                     *(confidence*f for f in flags)])
    return rows


def select(item,rule):
    scores = [sum(a*b for a,b in zip(row,rule["weights"],strict=True)) for row in features(item)]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid selector score")
    return item["points"][max(range(len(scores)),key=scores.__getitem__)]


def locate(net,image,label,policy):
    item = candidates(net,image,label)
    choice = select(item,policy)
    return dict(xy=choice["xy"],confidence=choice["confidence"],zoomed=item["crops"]>0,
                accepted=choice["kind"]!="global",view=choice["kind"],crops=item["crops"])
