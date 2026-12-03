"""Render requested real frames with the existing data runtime (CPU only)."""
import argparse,json
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image,ImageDraw
from build_visual_pair import decode_image,HEAD

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--frames',required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();r=json.loads(args.request.read_text());frames=json.loads(args.frames)
    path=Path(r['canonical_parquet']);root=path.parents[2]
    cams=[HEAD,'observation.images.cam_left_wrist','observation.images.cam_right_wrist']
    table=pq.read_table(path,columns=cams);args.output.mkdir(parents=True,exist_ok=True)
    outputs=[]
    for offset in range(0,len(frames),4):
        selected=frames[offset:offset+4]
        sheet=Image.new('RGB',(720,len(selected)*204),'white');draw=ImageDraw.Draw(sheet)
        for row,index in enumerate(selected):
            draw.text((4,row*204+4),f'frame {index} | head / left wrist / right wrist',fill='black')
            for col,cam in enumerate(cams):
                rgb=decode_image(table[cam][index].as_py(),root)
                sheet.paste(Image.fromarray(rgb).resize((240,180)),(col*240,row*204+24))
        dest=args.output/f'page-{offset//4}.png';sheet.save(dest);outputs.append(str(dest))
    print(json.dumps(outputs))
if __name__=='__main__':main()
