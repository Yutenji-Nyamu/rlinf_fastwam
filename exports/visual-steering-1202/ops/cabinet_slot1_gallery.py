"""Render the selected cabinet expert's failure review as a standalone local file."""
import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = ['闭爪没夹住', '接触没带起', '搬运中脱手', '偏左就松手', '落下后滑偏']
SIGNALS = {'pushed':'抓前移位', 'empty_lift':'手升物未升', 'carry_lost':'持物接触中断',
           'released_outside':'远处脱手', 'settled_off_center':'开爪后仍偏'}
# Each diagnosis is keyed to this checkpoint and this replay only.
NOTES = [
    (877,0,'魔方被推到柜子左边','第 27 步开始碰到魔方。第 50 步它已横移 11.7 厘米，左爪到第 56 步才闭合。后面虽有单指接触，始终没夹住。','先张爪、退开，从当前位置重找抓面。',[27,40,50,56,200]),
    (964,0,'魔方在闭爪前撞上柜体','第 40 步两指短暂碰到魔方，接着失去接触。第 42 步魔方碰到柜体，第 50 步已偏离起点 21.8 厘米。','按魔方现在的位置确定抓姿，先检查靠柜一侧的手指空间。',[40,42,50,54]),
    (1008,0,'面包被推出抓取范围','第 38–42 步只有一侧手指碰到面包。第 50 步面包已移走 25.1 厘米，手在第 55 步闭合。','退开后重新定位。若物品不可达，从第一次接触前重做接近。',[38,42,50,55]),
    (1242,0,'一侧手指一直贴着纸牌','第 50 步纸牌离原位 7.4 厘米。第 51–189 步一直有手指接触，却没形成双指夹持。','先退开给手指留出包夹空间，再对准纸牌。',[42,51,53,189,200]),
    (70,0,'手机在闭爪前飞出桌面','第 37 步手指开始接触。第 47 步手机已移出抓取范围，第 49 步跌到初始高度下方超过 10 厘米。第 56 步才闭爪。','回到第 37 步以前，修改接近姿态。落地后无法就地重抓。',[37,45,47,49,56]),
    (281,0,'魔方在等待闭爪时已掉下桌','第 35–38 步只有单指接触。第 39 步横移超过 6 厘米，第 46 步已落到桌面下，闭爪发生在第 57 步。','回到第 35 步以前，修正进爪方向。',[35,38,39,46,57]),
    (819,0,'手指弹飞手机，短暂升高','第 51–53 步两指碰到手机，但还没闭合。第 56 步手机一度高出起点 24.1 厘米，第 58 步已掉下桌。','回到第 40 步首次接触前，重新示范靠近和夹持。高度单独不能证明抓稳。',[40,51,54,56,58]),
    (929,1,'左手抬起，鼠标留在桌上','第 65–184 步双指都贴着鼠标。到第 200 步，左手比闭爪时抬高 16.1 厘米，鼠标高度几乎没变。','保留已拉开的抽屉，左爪退开后重新夹住鼠标，再验跟随。',[56,65,184,185,200]),
    (1176,1,'纸牌先移位，后接触也没带起','第 41 步纸牌已被推开。第 102–183 步双指又碰到它。到第 200 步手升高 14.9 厘米，纸牌仍在桌上。','第一次位移时就可重定位。若已等到抬升，保持右手不动再抓。',[41,54,102,183,200]),
    (1681,1,'纸牌被顶高后停住了','闭爪时纸牌已高出起点约 2 厘米。第 54–185 步有双指接触，后来手升高 14.5 厘米，牌没有随手升高。','从纸牌当前姿态重新选抓面，不把倾斜造成的升高当成抬起。',[41,54,185,187,200]),
    (1895,1,'抬手前就失去了双指接触','第 150 步后双指接触开始断续，到第 170 步后完全脱开。第 200 步左手已抬高 16.9 厘米，纸牌没升高。','重新夹持并确认小幅抬手时物品能跟上。',[55,150,170,182,200]),
    (563,2,'订书机碰柜后先掉，手很久后才开','第 222 步订书机接触柜体，下一步双指已脱离。直到第 289 步夹爪才充分张开，此时物品已在目标左边 17.7 厘米。','优先回到碰柜前，持稳后抬高越过侧沿。检查失手后能否从桌上重抓。',[218,222,223,224,289]),
    (1519,2,'手机掉在左边，空手却移到了目标上方','手机第 219 步碰柜，第 224 步失去双指接触。第 248 步手已水平对准，手机仍在目标左侧 19.1 厘米。','先修持物进柜的路径。只调整最后松手位置没有用。',[219,223,224,225,248]),
    (1842,2,'肥皂提前脱手，落在抽屉靠里侧','第 217 步还夹着，第 218 步爪仍闭合，肥皂已脱离双指并碰到抽屉。第 253 步张开时纵向偏了 9.3 厘米。','从脱手前降低横移速度，夹到目标上方再放。已落在抽屉内的样本单独看。',[217,218,219,249,253]),
    (1471,3,'肥皂还在抽屉左侧，夹爪就张开了','第 241 步肥皂和手分别在目标左侧 14.8 和 14.4 厘米。第 244 步失去接触，到第 245 步物品已落回桌面高度。','从仍持物的状态接手，越过左沿、居中、下降，再松手。',[237,241,243,244,245]),
    (1805,3,'鼠标被放在了抽屉左边','第 248 步夹爪已充分张开，鼠标仍偏左 14.1 厘米。第 249 步失去接触，下一步已向左偏了 20.4 厘米。','在打开夹爪前补完横移。掉落后要重新定位。',[240,244,248,249,250]),
    (223,4,'肥皂进了抽屉，落下后向左滑偏','第 237–250 步位置达标。第 250 步偏左 2.0 厘米，开合值 0.56。第 254 步张到 0.88，已偏左 5.48 厘米。','在中心上方放低后短暂停稳，再打开并垂直撤手。',[237,249,250,251,254]),
    (1685,4,'订书机仅有一个动作末位置达标','第 251 步纵向仅偏 0.6 厘米，开合值 0.54。下一步已偏 9.0 厘米。第 255 步开合值超过 0.8 时，纵向仍偏 7.56 厘米。','先让订书机在目标处稳定，再松爪，避免落地后纵向滑动。',[250,251,252,255]),
    (1954,4,'肥皂滑过左侧边界','第 236–251 步位置达标。第 251 步开合值 0.60，偏左 3.8 厘米。第 254 步开合值 0.83，偏左 5.73 厘米。','降低释放高度，检查松爪到撤手这段的横向位移。',[236,250,251,252,254]),
]


def build(report, tracks, frames, template):
    assert report['checkpoint'] == 'slot1-final-50000'
    assert report['archive']['files']['size_prompt.pt'].startswith('8a9e0a2ada9d')
    by_id = {x['seed']:x for x in report['failures']}
    expected = {k for mode,k,ok,n in json.loads(tracks.read('scores.json')) if mode=='slot1-final' and not ok}
    assert set(by_id) == expected == {r[0] for r in NOTES} == set(map(int,frames))
    assert len(expected) == len(NOTES) == 19
    cases = []
    for seed, group, title, finding, plan, steps in NOTES:
        rec = by_id[seed]
        with np.load(io.BytesIO(tracks.read(f'slot1-final-{seed}.npz'))) as ds:
            m, origin = ds['m'], ds['init']
        assert len(m) == 700 and np.array_equal(m[:,0], np.arange(1,701))
        assert rec['reason'] == ['no_pinch','no_carry','offset','offset','release'][group]
        src = frames[str(seed)]
        for key, data in src.items():
            im = Image.open(io.BytesIO(base64.b64decode(data,validate=True)))
            assert im.size == (320,240) and im.format == 'PNG'
            im.verify()
        idx = rec['close']-1
        err = (m[:,1:3]-m[:,4:6])*100
        height = (m[:,3]-origin[0,2])*100
        drift = np.linalg.norm(m[:,1:3]-origin[0,:2], axis=1)*100
        arm = (m[:,9]-m[idx,9])*100
        geometry = (np.abs(err)<5).all(1)&(height>.7)&(height<12)
        grip = m[:,13]
        series = np.column_stack([err, height, grip, drift, arm, geometry, grip>.8])
        signal, kind = rec['alert']
        boundary = ((signal + 49) // 50) * 50
        pos = boundary - 1
        door_cm = float((origin[1, 1] - m[pos, 5]) * 100)
        if group < 2:
            if height[pos] < -10:
                hint = '物品已掉下桌，需回看接触前'
            elif door_cm >= 12.5:
                hint = f'抽屉已开 {door_cm:.1f} 厘米，保留开度重抓'
            else:
                hint = '抽屉还未打开，可先尝试重抓'
        else:
            hint = '物品已在抽屉内，检查落点' if seed in (1842,223,1685,1954) else '物品已脱手，检查是否可重抓'
        pics = [0,50,250 if seed==281 else 200,700] if group<2 else [200,250,300,700]
        jumps = sorted(set(steps+[signal,boundary]))
        cases.append(dict(k=seed, g=group, title=title, item=rec['item'], finding=finding, plan=plan, steps=jumps,
                          signal=signal, kind=SIGNALS[kind], pics=pics, boundary=boundary, hint=hint, drawer=round(rec['drawer_max_mm']/10,1),
                          series=series.round(3).tolist(), images=src, close=idx+1, drop=seed in (70,281,819),
                          inDrawer=seed in (1842,223,1685,1954)))
    return template.replace('/*DATA*/null',json.dumps(cases,ensure_ascii=False,separators=(',',':'))).replace(
        '/*LABELS*/null',json.dumps(LABELS,ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('report','tracks','frames','output'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    template = Path(__file__).with_name('cabinet_slot1_view.html').read_text(encoding='utf8')
    with zipfile.ZipFile(args.tracks) as tracks:
        images = json.loads(next(line for line in args.frames.read_bytes().splitlines() if line.startswith(b'{')))
        page = build(json.loads(args.report.read_bytes()), tracks, images, template)
    args.output.write_text(page,encoding='utf8')
    print(len(images), sum(map(len, images.values())), args.output.stat().st_size)
