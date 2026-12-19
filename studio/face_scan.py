"""Optional CPU check for repeated face detections between vision samples."""
from pathlib import Path


def scan(path, insert=False):
    try:
        import cv2
    except (ImportError, OSError):
        return None
    # Some OpenCV builds include cv2.data but omit the cascade API.
    folder = getattr(getattr(cv2,"data",None),"haarcascades",None)
    if not folder or not all(callable(getattr(cv2,name,None)) for name in ("CascadeClassifier","VideoCapture")):
        return None
    types = ["frontalface_default","profileface"]
    if insert:
        types.append("eye")
    capture = None
    try:
        detectors = {kind:cv2.CascadeClassifier(str(Path(folder)/f"haarcascade_{kind}.xml"))
                     for kind in types}
        capture = cv2.VideoCapture(str(path))
        tracks = {}
        frame = 0
        while True:
            ok, image = capture.read()
            if not ok:
                return None
            frame += 1
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            if gray.shape[1]>1024:
                gray = cv2.resize(gray,(1024,round(1024*gray.shape[0]/gray.shape[1])))
            # Reflected padding lets a partial profile at a crop edge be tested.
            pad = gray.shape[1]//6
            gray = cv2.copyMakeBorder(gray,0,0,pad,pad,cv2.BORDER_REFLECT)
            gray = cv2.convertScaleAbs(gray,alpha=1.75)
            for kind, detector in detectors.items():
                if detector.empty():
                    continue
                for flip in ([False,True] if kind=="profileface" else [False]):
                    view = cv2.flip(gray,1) if flip else gray
                    hits = detector.detectMultiScale(view,1.1,6,minSize=(28,28))
                    current = []
                    for x,y,w,h in hits:
                        if x+w<=pad or x>=view.shape[1]-pad:
                            continue
                        last = tracks.get((kind,flip),[])
                        count = 1+max((n for a,b,size,n in last if abs(x-a)+abs(y-b)<w*.5 and .7*size<w<1.4*size),default=0)
                        if count>=3:
                            fps = capture.get(cv2.CAP_PROP_FPS)
                            return (frame-2)/fps if fps>0 else None
                        current.append((x,y,w,count))
                    tracks[kind,flip] = current
    except (cv2.error, AttributeError, OSError):
        return None  # Keep the regular vision samples on unsupported codecs.
    finally:
        if capture is not None:
            capture.release()
