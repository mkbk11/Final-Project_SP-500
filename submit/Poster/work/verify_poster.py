from pathlib import Path
import hashlib,json,re
import pymupdf as fitz
import zxingcpp
from PIL import Image

OUT=Path(__file__).resolve().parents[1]
doc=fitz.open(OUT/'SP500_Poster_A0_Classic_Refined.pdf')
assert len(doc)==1
p=doc[0]
assert abs(p.rect.width*25.4/72-841)<.01
assert abs(p.rect.height*25.4/72-1189)<.01
t=p.get_text()
(OUT/'work/pdf_text.txt').write_text(t)
words=re.findall(r"\b[A-Za-z]+(?:[-'][A-Za-z]+)*\b",t)
assert 400<=len(words)<=600,len(words)
for needle in ['0.543','0.558','0.908','91.43','93.00%','71.18%','19.25%','6,020','3,593','41.65%','0.9755','70.64%']:
    assert needle in t,needle
numbers=sorted(int(x) for x in re.findall(r'Fig\. (\d+)\.',t))
assert numbers==list(range(1,13)),numbers
modules=sorted(int(x) for x in re.findall(r'^(0[1-8])$',t,re.M))
assert modules==list(range(1,9)),modules
p.get_pixmap(matrix=fitz.Matrix(.68,.68),alpha=False).save(OUT/'SP500_Poster_Preview.png')
p.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(OUT/'work/full_review.png')
s=p.rect.width/1682
for name,box in [('top',(0,0,1682,550)),('data',(30,554,566,2144)),('protocol',(580,554,1104,2144)),('results',(1122,554,1650,2144)),('bottom',(30,2155,1650,2378))]:
    clip=fitz.Rect(*(v*s for v in box))
    p.get_pixmap(matrix=fitz.Matrix(1,1),clip=clip,alpha=False).save(OUT/'work'/f'{name}_review.png')
qrs=[]
for q in json.loads((OUT/'work/qr_positions.json').read_text()):
    clip=fitz.Rect(q['x']*s,q['y']*s,(q['x']+q['size'])*s,(q['y']+q['size'])*s)
    pix=p.get_pixmap(matrix=fitz.Matrix(2,2),clip=clip,alpha=False)
    im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    found=zxingcpp.read_barcodes(im)
    assert found and found[0].text==q['url']
    qrs.append(found[0].text)
outside=[]
for b in p.get_text('dict')['blocks']:
    if b['type']!=0:continue
    for l in b['lines']:
        for span in l['spans']:
            if not p.rect.contains(fitz.Rect(span['bbox'])):outside.append(span['text'])
assert not outside,outside
manifest=json.loads((OUT/'sources/input_manifest.json').read_text())
for f in manifest['files']:
    assert hashlib.sha256((OUT/'sources'/f['path']).read_bytes()).hexdigest()==f['sha256']
result={'page_count':1,'size_mm':[841,1189],'alphabetic_word_count':len(words),'modules':modules,'figures':numbers,'qr_decoded':qrs,'outside_page_text':outside,'input_hashes_verified':len(manifest['files'])}
(OUT/'VALIDATION.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
