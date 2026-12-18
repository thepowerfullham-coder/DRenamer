"""Make local, synthetic PDFs only. Reuses DRenamer fixture dependencies, no downloads."""
import argparse
import subprocess
import sys
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def make_vector(out):
    doc = PdfWriter()
    page = doc.add_blank_page(595, 842)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): doc._add_object(font)})})
    body = DecodedStreamObject()
    body.set_data(b"""q 1 0 0 1 55 14 cm
0.7 w 0 0 525 156 re S 184 0 m 184 156 l S 184 114 m 525 114 l S
382 57 m 525 57 l S 184 43 m 382 43 l S 382 0 m 382 114 l S
BT /F1 14 Tf 200 129 Td (QA.120.01) Tj ET
BT /F1 13 Tf 200 96 Td (MAIN) Tj 0 -14 Td (HOUSING) Tj ET
Q""")
    page[NameObject("/Contents")] = doc._add_object(body)
    doc.write(out / "vector-quality.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use a new empty local directory; no existing files will be overwritten.")
    subprocess.run([sys.executable,str(Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "generate_scan.py"),"--output",str(out)],check=True)
    make_vector(out)
    src = PdfReader(out / "scan-form1.pdf").pages[0].images[0].image.convert("RGB")
    if src.size != (1650,2340):
        raise ValueError("unexpected fixture dimensions")
    faded = src.copy()
    # Leave locator rules intact; the low-contrast interior is a crop-only stress case.
    window = (690,2000,1200,2175)
    faded.paste(src.crop(window).convert("L").point(lambda x: 199+round(40*x/255)).convert("RGB"),window)
    faded.save(out / "low-contrast-quality.pdf", resolution=200)
    shifted = Image.new("RGB",(1770,2440),"white")
    shifted.paste(src,(30,20))
    draw = ImageDraw.Draw(shifted)
    draw.line((1249,2030,1600,2030),fill="black",width=4)
    shifted.save(out / "different-frame-quality.pdf",resolution=200)
    mixed = src.copy()
    d = ImageDraw.Draw(mixed); d.rectangle((690,1875,1595,1978),fill="white")
    d.text((780,1894),"QA.0O-81lI",font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",55),fill="black")
    mixed.save(out / "mixed-glyphs-quality.pdf",resolution=200)
    unreadable = src.copy()
    d = ImageDraw.Draw(unreadable); d.rectangle((690,1875,1595,1978),fill="white")
    d.line((766,1945,825,1945),fill=(191,191,191),width=2)
    unreadable.save(out / "unreadable-quality.pdf",resolution=200)
    blank = src.copy(); d=ImageDraw.Draw(blank)
    d.rectangle((690,1875,1595,1978),fill="white"); d.rectangle(window,fill="white")
    blank.save(out / "negative-quality.pdf",resolution=200)
    # Known-empty controls: speckle and rules masquerading as faded letters.
    for pattern in ("noise","grid"):
        im=src.copy()
        layer=Image.new("L",(510,175),250)
        pen=ImageDraw.Draw(layer)
        if pattern=="noise":
            rng=random.Random(301243)
            for _ in range(6000):
                x,y=rng.randrange(510),rng.randrange(175)
                pen.rectangle((x,y,x+1,y+1),fill=rng.randrange(202,235))
        else:
            for x in range(0,510,17): pen.line((x,0,x,175),fill=212,width=2)
            for y in range(0,175,19): pen.line((0,y,510,y),fill=216,width=2)
        im.paste(layer.convert("RGB"),window)
        im.save(out / (pattern+"-quality.pdf"),resolution=200)


if __name__ == "__main__":
    main()
