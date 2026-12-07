"""Box-prompted SAM observations of RoboTwin size blocks, in head-camera pixels.

Provide agent boxes to initialize identity when available. The clean-table bootstrap
and subsequent box proposals use RGB only. Mask/depth are observations, never actor
poses. Instantiate one predictor per GPU worker and one tracker per episode.
"""
from pathlib import Path

import cv2
import numpy as np


NAMES = ("large", "middle", "small")
UNKNOWN = {"visible": False, "uv": None, "world_xyz": None}


def make_predictor(checkpoint, device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(Path(checkpoint)), device=device)
    return SAM2ImagePredictor(model)


def _components(mask, min_area):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [tuple(map(int, (x, y, x + w, y + h))) for x, y, w, h, area in stats[1:count]
            if area >= min_area and 0.40 <= w / h <= 2.4]


def world_from_depth(depth, K, E):
    """Optical-axis depth in metres; E maps world XYZ into OpenCV camera axes."""
    v,u = np.indices(depth.shape, dtype=np.float32)
    cam = np.stack(((u-K[0,2])*depth/K[0,0], (v-K[1,2])*depth/K[1,1], depth), axis=-1)
    return (cam - E[:3,3]) @ E[:3,:3]


def tabletop(world):
    workspace = np.isfinite(world).all(axis=2) & (abs(world[...,0])<.35) & (abs(world[...,1])<.22)
    z = world[...,2][workspace]
    if len(z) < 100:
        return None
    hist, edges = np.histogram(z, bins=max(20,min(500,int(np.ptp(z)/.002+1))))
    idx = np.argmax(hist)
    return float(np.median(z[(z>=edges[idx]) & (z<=edges[idx+1])]))


def bootstrap_size_boxes(rgb, world_xyz=None):
    """Three visibly isolated cubes at clean reset. Return {} for ambiguous scenes."""
    h, w = rgb.shape[:2]
    if world_xyz is not None:
        plane = tabletop(world_xyz)
        if plane is not None:
            world=world_xyz
            height=world[...,2]-plane
            # All three clean-reset cubes rest on a common support plane.
            # Rank their measured physical heights even at the camera border.
            fg=(abs(world[...,0])<.34) & (abs(world[...,1])<.18) & (height>.010) & (height<.09)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
            candidates=[]
            for i in range(1,count):
                x,y,bw,bh,n=stats[i]
                if n<h*w*.002 or not .34 < bw/bh < 2.5:
                    continue
                top=float(np.percentile(height[labels==i],80))
                candidates.append((top, (int(x),int(y),int(x+bw),int(y+bh))))
            candidates.sort(reverse=True)
            if len(candidates)==3 and min(candidates[i][0]-candidates[i+1][0] for i in (0,1))>.002:
                return dict(zip(NAMES,[b for _,b in candidates]))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # White work surface and fixed clean head camera. Gray pieces can appear
    # here too. Avoid the two arms at extreme left/right and the table edge.
    signal = (hsv[..., 1] > 27) | (hsv[..., 2] < 175)
    roi = np.zeros((h, w), np.uint8)
    roi[int(.23 * h):int(.73 * h), :] = 1
    smooth = cv2.morphologyEx((signal & roi).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    boxes = _components(smooth, h * w * .0012)
    boxes = [b for b in boxes if b[0] > 1 and b[2] < w - 1 and b[1] > .23*h and b[3] < .73*h]
    if len(boxes) != 3:
        return {}
    boxes.sort(key=lambda b: (b[2]-b[0]) * (b[3]-b[1]), reverse=True)
    return dict(zip(NAMES, boxes))


def masked_observation(mask, world_xyz=None):
    """Pick a robust interior point. Depth comes from observed pixels near it."""
    mask = np.asarray(mask, dtype=np.uint8)
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    clearance = distance.max()
    if clearance < 2:
        return dict(UNKNOWN)
    v, u = np.where(distance >= clearance - .5)
    center = np.array([u.mean(), v.mean()])
    i = np.argmin((u - center[0]) ** 2 + (v - center[1]) ** 2)
    uv = [int(u[i]), int(v[i])]
    xyz = None
    if world_xyz is not None:
        if world_xyz.shape != (*mask.shape, 3):
            raise ValueError("world_xyz must be registered to the current head RGB")
        ys, xs = np.where(distance >= max(1.0, .08 * clearance))
        pts = world_xyz[ys, xs]
        pts = pts[np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts,axis=1) > 0)]
        if len(pts) >= 3:
            ztop=np.percentile(pts[:,2],83)
            top=pts[np.abs(pts[:,2]-ztop)<.003]
            if len(top)>=max(8,len(pts)*.12):
                # On an upright cube the visible horizontal top face has the
                # same XY centre as the body. The front face biases XY.
                xyz=((np.percentile(top,4,axis=0)+np.percentile(top,96,axis=0))/2).tolist()
    y, x = np.nonzero(mask)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    outline=cv2.approxPolyDP(max(contours,key=cv2.contourArea),1.5,True).reshape(-1,2).tolist()
    return dict(visible=True, uv=uv, world_xyz=xyz, mask_box=[int(x.min()), int(y.min()),
                int(x.max()+1), int(y.max()+1)], contour_uv=outline,clearance_px=round(float(clearance), 2))


def _overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w*h / max(1, min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])))


class SizeBlockVision:
    def __init__(self, predictor):
        self.predictor = predictor
        self.appearance = {}
        self.last_box = {}
        self.top_color = {}

    def observe(self, rgb, boxes_xyxy=None, world_xyz=None):
        rgb = np.array(rgb, dtype=np.uint8, order="C", copy=True)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        boxes = boxes_xyxy
        if boxes is None:
            boxes = self._propose(lab, world_xyz) if self.appearance else bootstrap_size_boxes(rgb, world_xyz)
        obs = {name: dict(UNKNOWN) for name in NAMES}
        if not boxes:
            return obs
        plane = tabletop(world_xyz) if world_xyz is not None else None
        self.predictor.set_image(rgb)
        approved = {}
        h, w = rgb.shape[:2]
        for name, box in boxes.items():
            if name not in obs:
                raise ValueError(f"unknown block identity {name}")
            b = np.asarray(box, dtype=np.float32)
            if b.shape != (4,) or not np.isfinite(b).all() or not (0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h):
                continue
            masks, scores, _ = self.predictor.predict(box=b, multimask_output=False)
            item = masked_observation(masks[0], world_xyz)
            if not item["visible"] or scores[0] < .65 or _overlap(item["mask_box"], b) < .65:
                continue
            xyz = item["world_xyz"]
            if xyz is not None and plane is not None and not plane+.008 <= xyz[2] <= plane+.26:
                # The observed table or overhead robot links can replace an
                # occluded cube. This is the clean tabletop sorting workspace.
                continue
            top_color=None
            if xyz is not None:
                top_mask=masks[0].astype(bool) & (np.abs(world_xyz[...,2]-xyz[2])<.003)
                if np.count_nonzero(top_mask)>=8:
                    top_color=np.median(lab[top_mask],axis=0)
                if name in self.top_color and top_color is not None:
                    # The upper visible surface of a partly hidden cube can
                    # belong to another cube. Compare it with *all* reset IDs.
                    delta={n:np.linalg.norm((top_color-col)*[.55,1,1]) for n,col in self.top_color.items()}
                    if min(delta.values())+2.2 < delta[name] or delta[name]>18:
                        continue
                    side=self.appearance[name][2]
                    measured=xyz[2]-plane if plane is not None else None
                    if side and measured is not None:
                        if measured<side-.005:
                            continue
                        if any(h and abs(measured-h)<.003 and abs(measured-side)>.006
                               for n,(_,_,h) in self.appearance.items() if n!=name):
                            continue
            mask_area = int(masks[0].sum())
            if not .18 <= mask_area / ((b[2]-b[0])*(b[3]-b[1])) <= 2.0:
                continue
            colors = lab[masks[0].astype(bool)]
            color = np.median(colors, axis=0)
            if name in self.appearance:
                ref, old_area, _ = self.appearance[name]
                if np.linalg.norm(color - ref) > 35 or not .18 < mask_area/old_area < 3.0:
                    continue
            approved[name]=(item, color, mask_area, top_color)
            item["score"]=round(float(scores[0]),3)
            item["prompt_box"]=list(map(int,b))
        conflicts = {a for a in approved for b in approved if a!=b and
                     _overlap(approved[a][0]["mask_box"],approved[b][0]["mask_box"]) > .45}
        for i,a in enumerate(NAMES):
            for b in NAMES[i+1:]:
                if a not in approved or b not in approved or a not in self.appearance or b not in self.appearance:
                    continue
                pa,pb=approved[a][0]["world_xyz"],approved[b][0]["world_xyz"]
                ha,hb=self.appearance[a][2],self.appearance[b][2]
                if pa is None or pb is None or not ha or not hb:
                    continue
                if abs(pa[2]-ha/2-pb[2]+hb/2)<.45*min(ha,hb) and np.linalg.norm(np.subtract(pa[:2],pb[:2]))<.43*(ha+hb):
                    # A foreground strip and the cube behind it cannot both
                    # occupy the same physical volume. Abstain on both IDs.
                    conflicts.update((a,b))
        for name, (item, color, area, top_color) in approved.items():
            if name not in conflicts:
                height=None
                if item["world_xyz"] is not None and plane is not None:
                    height=item["world_xyz"][2]-plane
                self.appearance.setdefault(name, (color, area, height))
                if top_color is not None:
                    self.top_color.setdefault(name,top_color)
                half=self.appearance[name][2]
                if item["world_xyz"] is not None and half is not None:
                    item["world_xyz"][2]-=half/2
                self.last_box[name]=item["mask_box"]
                obs[name]=item
        return obs

    def _propose(self, lab, world_xyz):
        boxes = {}
        plane=tabletop(world_xyz) if world_xyz is not None else None
        for name, (ref, area, _) in self.appearance.items():
            match = np.linalg.norm(lab - ref, axis=-1) < 25
            if world_xyz is not None:
                if plane is not None:
                    match &= (world_xyz[...,2] > plane+.008) & (abs(world_xyz[...,0]) < .40) & (abs(world_xyz[...,1]) < .32)
            candidates = _components(match, max(16, area * .14))
            candidates = [b for b in candidates if .18*area < (b[2]-b[0])*(b[3]-b[1]) < 2.6*area]
            if len(candidates) == 1:
                boxes[name] = candidates[0]
            else:
                near=[b for b in candidates if _overlap(b,self.last_box[name])>.25]
                if len(near)==1:
                    boxes[name]=near[0]
                elif not near:
                    # An attempted mask at the last seen location must again
                    # pass its colour, area and identity checks this frame.
                    boxes[name]=self.last_box[name]
        return boxes
