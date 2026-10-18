"""Prepare immutable benchmark annotations for visual QA in CVAT."""
from __future__ import annotations
import csv, math, shutil, tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from PIL import Image, ImageDraw, ImageFont

ROOT=Path.home()/"projects/searchdiffusion-dataset"; SOURCE=ROOT/"benchmark_v1"; OUTPUT=ROOT/"annotation_qa_v1"
CLASSES=["chair","door","fire extinguisher","table","laptop","backpack"]
COLORS=["#00BB66","#2478FF","#FF3030","#00B9C9","#FF9900","#A855F7"]
EXTENSIONS={".jpg",".jpeg",".png"}; EXPECTED_IMAGES=45
# Six-decimal YOLO serialization can move an edge by <=1e-6. This admits only 1e-5.
NORMALIZED_TOLERANCE=1e-5; TILE_WIDTH,TILE_HEIGHT,HEADER_HEIGHT,COLUMNS,PER_PAGE=520,360,36,3,9

class AnnotationError(ValueError): pass
def err(path,line,cls,values,reason): return AnnotationError(f"{path}:{line}: class={cls}, yolo={values}: {reason}")

def parse_annotation(line,label_path,line_number):
    p=line.split()
    if len(p)!=5: raise AnnotationError(f"{label_path}:{line_number}: expected 5 fields, got {len(p)}")
    try: cls=int(p[0])
    except ValueError as e: raise AnnotationError(f"{label_path}:{line_number}: invalid class ID {p[0]!r}") from e
    if not 0<=cls<len(CLASSES): raise err(label_path,line_number,cls,p[1:],"class ID is outside 0..5")
    try: values=tuple(float(v) for v in p[1:])
    except ValueError as e: raise err(label_path,line_number,cls,p[1:],"coordinates are not numeric") from e
    if not all(math.isfinite(v) for v in values): raise err(label_path,line_number,cls,values,"coordinates must be finite")
    xc,yc,bw,bh=values
    if bw<=0 or bh<=0: raise err(label_path,line_number,cls,values,"width and height must be positive")
    edges=(xc-bw/2,yc-bh/2,xc+bw/2,yc+bh/2)
    overflow=(max(0.,-edges[0]),max(0.,-edges[1]),max(0.,edges[2]-1),max(0.,edges[3]-1))
    if max(overflow)>NORMALIZED_TOLERANCE:
        raise err(label_path,line_number,cls,values,f"bbox edges={edges} exceed normalized bounds by {overflow} (tolerance={NORMALIZED_TOLERANCE})")
    return cls,values,edges,overflow

def load_labels(path): return [parse_annotation(line,path,n) for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1) if line.strip()]
def images_for(source,expected):
    images=sorted(p for p in (source/"images").iterdir() if p.suffix.lower() in EXTENSIONS)
    if len(images)!=expected: raise RuntimeError(f"Expected {expected} images, found {len(images)}")
    stems={p.stem for p in images}; labels={p.stem for p in (source/"labels").glob("*.txt")}
    if stems!=labels: raise FileNotFoundError(f"Image/label mismatch: missing labels={sorted(stems-labels)}, labels without images={sorted(labels-stems)}")
    if (source/"classes.txt").read_text(encoding="utf-8").splitlines()!=CLASSES: raise RuntimeError("classes.txt does not match required six-class schema")
    return images
def safe_remove(path,root,name):
    if path.resolve().parent!=root.resolve() or path.name!=name: raise RuntimeError(f"Refusing to remove unsafe path: {path}")
    shutil.rmtree(path)
def preview_font():
    path=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path),15) if path.exists() else ImageFont.load_default()

def sheets(paths,out):
    for start in range(0,len(paths),PER_PAGE):
        batch=paths[start:start+PER_PAGE]; sheet=Image.new("RGB",(COLUMNS*TILE_WIDTH,math.ceil(len(batch)/COLUMNS)*(TILE_HEIGHT+HEADER_HEIGHT)),"white"); draw=ImageDraw.Draw(sheet)
        for i,path in enumerate(batch):
            with Image.open(path) as src: thumb=src.copy(); thumb.thumbnail((TILE_WIDTH,TILE_HEIGHT))
            canvas=Image.new("RGB",(TILE_WIDTH,TILE_HEIGHT),"#222222"); canvas.paste(thumb,((TILE_WIDTH-thumb.width)//2,(TILE_HEIGHT-thumb.height)//2))
            x,y=(i%COLUMNS)*TILE_WIDTH,(i//COLUMNS)*(TILE_HEIGHT+HEADER_HEIGHT); draw.text((x+8,y+8),f"{start+i+1:02d} | {path.name[:38]}",fill="black"); sheet.paste(canvas,(x,y+HEADER_HEIGHT))
        sheet.save(out/f"qa_page_{start//PER_PAGE+1:02d}.jpg",quality=92)
def archives(staging,images,labels):
    lines=[f"images/train/{p.name}" for p in sorted(images.iterdir())]
    yaml="\n".join(["path: ./","train: train.txt",f"nc: {len(CLASSES)}","names:"]+[f"  {i}: '{n}'" for i,n in enumerate(CLASSES)])+"\n"; train="\n".join(lines)+"\n"
    (staging/"data.yaml").write_text(yaml,encoding="utf-8"); (staging/"train.txt").write_text(train,encoding="utf-8")
    with ZipFile(staging/"cvat_images.zip","w",ZIP_DEFLATED) as z:
        for p in sorted(images.iterdir()): z.write(p,p.name)
    with ZipFile(staging/"cvat_annotations.zip","w",ZIP_DEFLATED) as z:
        z.writestr("data.yaml",yaml); z.writestr("train.txt",train)
        for p in sorted(images.iterdir()): z.write(p,f"images/train/{p.name}")
        for p in sorted(labels.iterdir()): z.write(p,f"labels/train/{p.name}")

def write(source,stage,images):
    io,lo,po,so=stage/"images",stage/"labels",stage/"previews",stage/"contact_sheets"
    for p in (io,lo,po,so): p.mkdir(parents=True)
    counts=Counter(); records=[]; paths=[]; font=preview_font()
    for index,image_path in enumerate(images,1):
        label_path=source/"labels"/f"{image_path.stem}.txt"; annotations=load_labels(label_path)
        shutil.copy2(image_path,io/image_path.name); shutil.copy2(label_path,lo/label_path.name)
        with Image.open(image_path) as src: image=src.convert("RGB")
        w,h=image.size; draw=ImageDraw.Draw(image); present=set(); clipped=0
        for cls,_v,(a,b,c,d),overflow in annotations:
            x1,y1,x2,y2=a*w,b*h,c*w,d*h
            if any(overflow): clipped+=1; x1,y1,x2,y2=max(0,x1),max(0,y1),min(w,x2),min(h,y2)
            color,name=COLORS[cls],CLASSES[cls]; draw.rectangle((x1,y1,x2,y2),outline=color,width=max(2,round(w/400)))
            box=draw.textbbox((0,0),name,font=font); tw,th=box[2]-box[0],box[3]-box[1]; tx,ty=max(0,min(x1,w-tw-8)),max(0,y1-th-10)
            draw.rectangle((tx,ty,tx+tw+8,ty+th+6),fill=color); draw.text((tx+4,ty+3-box[1]),name,fill="white",font=font)
            counts[name]+=1; present.add(name)
        target=po/image_path.name; image.save(target,quality=92); paths.append(target)
        records.append({"index":index,"filename":image_path.name,"source":image_path.name.split("__",1)[0],"classes":";".join(sorted(present)),"objects":len(annotations),"preview_clipped_boxes":clipped,"qa_status":"pending","qa_notes":""})
    with (stage/"qa_checklist.csv").open("w",newline="",encoding="utf-8") as f: writer=csv.DictWriter(f,fieldnames=records[0]); writer.writeheader(); writer.writerows(records)
    sheets(paths,so); archives(stage,io,lo); return counts

def prepare_annotation_qa(source=SOURCE,output=OUTPUT,expected_images=EXPECTED_IMAGES):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents: raise RuntimeError("Output must not be the benchmark or one of its parents")
    images=images_for(source,expected_images); stage=Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-",dir=output.parent))
    try:
        counts=write(source,stage,images)
        if output.exists():
            backup=output.parent/f".{output.name}.previous"
            if backup.exists(): raise RuntimeError(f"Refusing to replace {output}: stale backup exists at {backup}")
            output.rename(backup)
            try: stage.rename(output)
            except Exception: backup.rename(output); raise
            safe_remove(backup,output.parent,backup.name)
        else: stage.rename(output)
        return counts
    finally:
        if stage.exists(): safe_remove(stage,output.parent,stage.name)
def main():
    counts=prepare_annotation_qa(); print("\n=== ANNOTATION QA PREPARED ==="); print(f"Images: {EXPECTED_IMAGES}"); print(f"Ground truth boxes: {sum(counts.values())}")
    for n in CLASSES: print(f"{n:<20}: {counts[n]}")
    print("Contact sheets: 5"); print(f"Output: {OUTPUT}"); print("\nFor CVAT: create a task with cvat_images.zip, then import annotations as Ultralytics YOLO Detection using cvat_annotations.zip.")
if __name__=="__main__": main()
