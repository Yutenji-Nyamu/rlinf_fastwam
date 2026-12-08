"""Build a portable clean-50 gallery with four actual native head images per episode."""
import base64
from io import BytesIO
import json
import zipfile
import h5py
import numpy as np
from PIL import Image

from size_native_rgb import native_rgb
from size_runtime import OUT


def photo(value):
    output=BytesIO()
    Image.fromarray(native_rgb(value)).save(output,format="JPEG",quality=82)
    return "data:image/jpeg;base64,"+base64.b64encode(output.getvalue()).decode("ascii")


def main():
    source=json.loads((OUT/"size-official-subtasks.json").read_bytes())
    d=source["distribution"]["official_source"]
    manifest=json.loads((OUT/"marked/source_manifest.json").read_bytes())
    record=next(x for x in manifest["sources"] if x["name"]=="blocks_ranking_size")
    episodes=[]
    with zipfile.ZipFile(record["native_archive"]) as z:
        for row in source["episodes"]:
            ep,n=row["episode"],row["frames"]
            ids=[0,row["physical_events"][0]["visual_confirm"],row["physical_events"][1]["visual_confirm"],n-1]
            indices=np.load(OUT/"marked"/"geometry"/f"episode_{ep:06}.npz")["canonical_native_indices"]
            with h5py.File(BytesIO(z.read(record["native_file_template"].format(episode_index=ep)))) as native:
                rgb=native["observation/head_camera/rgb"]
                pictures=[photo(rgb[int(indices[t])]) if t is not None else None for t in ids]
            episodes.append(dict(ep=ep,n=n,frames=ids,images=pictures,final_fallback=row["native_terminal_fallback"],
                                 arms=[s["arm"] for s in row["visual_spans"]]))
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>尺寸排序 · 三段实图</title><style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;max-width:1480px;margin:auto;padding:20px;color:#172a30;background:#f6f8f8}h1{font-size:26px;margin:.3em 0}nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}button,select{font:inherit;padding:5px 10px;border:1px solid #a1b4b5;border-radius:5px;background:white}button:disabled{opacity:.45}a{color:#12605c}.frames{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}figure{margin:0}img{display:block;width:100%;border-radius:6px}figcaption{margin:.35em 0}small{color:#42585b}@media(max-width:760px){.frames{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<p><a href="size-monitor-live-1207.html">评测与训练</a> · <a href="size-recoveries.html">成功恢复</a></p>
<h1>尺寸排序 · 三个子任务</h1><p>50 条官方 clean 示教。每行从初景读到终局，两张中间图是系统确认换块时看到的画面。</p>
<nav><button id="prev">上一条</button><label>轨迹 <select id="episode"></select></label><button id="next">下一条</button><small id="meta"></small></nav>
<p id="note"></p><div class="frames" id="frames"></div>
<script>const rows=DATA;const el=id=>document.getElementById(id),select=el("episode");
for(const r of rows){select.add(new Option(String(r.ep),r.ep))}
function show(i){i=Number.isInteger(i)&&i>=0&&i<rows.length?i:0;const r=rows[i];select.value=i;el("prev").disabled=i===0;el("next").disabled=i===rows.length-1;
el("meta").textContent=r.n+" 帧";el("note").textContent=r.final_fallback?"末次释放被遮挡，这条用官方成功终局结束大块段。":"夹爪松开后，系统在两次观测中确认积木已经放稳。";
const arms={left:"左手",right:"右手"};const captions=["初景","小块放稳 · "+arms[r.arms[0]],"中块放稳 · "+arms[r.arms[1]],"官方成功终局 · 大块段结束"];const area=el("frames");area.replaceChildren();
r.frames.forEach((t,j)=>{const fig=document.createElement("figure"),img=document.createElement("img"),cap=document.createElement("figcaption");img.alt=captions[j];if(r.images[j])img.src=r.images[j];cap.textContent="第 "+t+" 帧 · "+captions[j];fig.append(img,cap);area.append(fig)});history.replaceState(null,"","#"+i)}
select.onchange=()=>show(Number(select.value));el("prev").onclick=()=>show(Number(select.value)-1);el("next").onclick=()=>show(Number(select.value)+1);show(Number(location.hash.slice(1)));</script></html>'''
    (OUT/"size-subtask-gallery.html").write_text(html.replace("const rows=DATA;",
            "const rows="+json.dumps(episodes,separators=(",",":"))+";"),encoding="utf-8")
    print(len(episodes),sum(len(e["images"]) for e in episodes),d["revision"])


if __name__=="__main__":
    main()
