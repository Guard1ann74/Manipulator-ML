"""
Две ситуации для одной и той же команды: бутылка далеко (исполнимо) и рядом с коробкой (отказ).
Результат: two_situations.gif (анимация) и two_situations.png (ключевые кадры).
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import re
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import scene as S
from verifier import Verifier
from render import font

W, H = 520, 390
FRAMES_PER_SEG = 10
PLAN = ["pick(box_b)", "place(box_b, zone_1)", "home()"]
SEG_COUNT = {"pick": 3, "place": 3, "home": 1, "move_to": 1}

BOTTLE_OK_CANDIDATES = [(0.45, -0.28), (0.50, -0.30), (0.80, 0.05), (0.45, 0.30)]
BOTTLE_BAD = (0.60, 0.29)

PART_RU = {"a_gripper": "захват", "a_finger1": "захват", "a_finger2": "захват", "a_flange": "фланец",
           "a_j6": "запястье 3", "a_w2link": "запястье 2", "a_j5": "запястье 2", "a_w1link": "запястье 1",
           "a_j4": "запястье 1", "a_j4cap": "запястье 1", "a_j5cap": "запястье 2", "a_fore": "предплечье", "a_j3": "локоть", "a_j3cap": "локоть",
           "a_upper": "плечо", "a_j2": "плечевой сустав", "a_j2cap": "плечевой сустав"}
OBJ_RU = {"bottle": "бутылку", "cup": "стакан", "box_a": "коробку A", "box_b": "коробку B",
          "cam_post": "стойку камеры", "cam_beam": "балку камеры", "camera": "камеру",
          "shelf": "стеллаж", "table": "стол"}


def run_verifier(bottle_xy):
    S.OBJECTS["bottle"]["xy"] = bottle_xy
    v = Verifier()
    rec = []
    orig = v.first_collision

    def wrapped(q_from, q_to, ignore=()):
        hit = orig(q_from, q_to, ignore)
        rec.append((q_from.copy(), q_to.copy(), hit))
        return hit

    v.first_collision = wrapped
    return v, v.check(PLAN), rec


def add_sphere(scene, pos, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0, 0]), np.asarray(pos, float),
                        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scene.ngeom += 1


def overlay(img, top, bottom, color):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 28], fill=(255, 255, 255))
    dr.text((8, 5), top, fill=(30, 30, 30), font=font(15))
    dr.rectangle([0, H - 30, W, H], fill=(255, 255, 255))
    dr.text((8, H - 25), bottom, fill=color, font=font(14))
    return np.array(im)


def build_frames(v, r, rec, title):
    m = v.model
    d = mujoco.MjData(m)
    tcp = v.tcp
    rend = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.5, 0.05, -0.05]
    cam.distance = 1.7
    cam.azimuth = 300
    cam.elevation = -30

    bid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"obj_{n}") for n in S.OBJECTS}
    obj_pos = {n: np.array([o["xy"][0], o["xy"][1], S.TABLE_TOP_Z + o["h"] / 2])
               for n, o in S.OBJECTS.items()}
    holding = [None]
    trail = []
    frames = []                      # (img, tag)
    n_steps = len(PLAN)

    def draw(q, bottom, color, tag=None, marker=None, tint=()):
        d.qpos[:] = q
        for n, p in obj_pos.items():
            m.body_pos[bid[n]] = p
        mujoco.mj_forward(m, d)
        if holding[0]:
            m.body_pos[bid[holding[0]]] = d.site_xpos[tcp]
            mujoco.mj_forward(m, d)
        saved = []
        for g in tint:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            saved.append((gid, m.geom_rgba[gid].copy()))
            m.geom_rgba[gid] = [1.0, 0.1, 0.1, 1.0]
        rend.update_scene(d, camera=cam)
        for p in trail[::2]:
            add_sphere(rend.scene, p, 0.008, [0.1, 0.3, 1.0, 0.9])
        if marker is not None:
            add_sphere(rend.scene, marker, 0.025, [1.0, 0.0, 0.0, 0.95])
        img = rend.render().copy()
        for gid, rgba in saved:
            m.geom_rgba[gid] = rgba
        frames.append((overlay(img, title, bottom, color), tag))
        trail.append(d.site_xpos[tcp].copy())

    seg_info = []
    for si, line in enumerate(PLAN):
        for k in range(SEG_COUNT[line.split("(")[0]]):
            seg_info.append((si, k))

    draw(S.HOME_Q, "Старт: домашняя поза", (60, 60, 60), tag="start")
    trail.clear()

    hit_info = None
    for idx, (q_from, q_to, hit) in enumerate(rec):
        si, k = seg_info[idx]
        q_end = hit[2] if hit else q_to
        name = PLAN[si].split("(")[0]
        text = f"шаг {si+1}/{n_steps}: {PLAN[si]}"
        for t in np.linspace(0, 1, FRAMES_PER_SEG + 1)[1:]:
            draw(q_from + t * (q_end - q_from), text, (60, 60, 60))
        if hit:
            hit_info = (hit[0], hit[1], q_end)
            break
        args = [a.strip() for a in re.fullmatch(r"\w+\((.*)\)", PLAN[si]).group(1).split(",") if a.strip()]
        if name == "pick" and k == 1:
            holding[0] = args[0]
            frames[-1] = (frames[-1][0], "grasp")
        if name == "place" and k == 1:
            zx, zy = S.ZONES[args[1]]
            obj_pos[args[0]] = np.array([zx, zy, S.TABLE_TOP_Z + S.OBJECTS[args[0]]["h"] / 2])
            holding[0] = None
            frames[-1] = (frames[-1][0], "place")

    if hit_info:
        part, other, q_hit = hit_info
        d.qpos[:] = q_hit
        mujoco.mj_forward(m, d)
        cpos = None
        for i in range(d.ncon):
            c = d.contact[i]
            names = {v.gname(c.geom1), v.gname(c.geom2)}
            if part in names and other in names:
                cpos = c.pos.copy()
                break
        msg = f"ОТКАЗ: {PART_RU.get(part, part)} задевает {OBJ_RU.get(other, other)}"
        for _ in range(3):
            draw(q_hit, msg, (190, 40, 40), tag="final", marker=cpos, tint=(part, other))
    else:
        msg = f"ИСПОЛНИМО: все {n_steps} шага без нарушений"
        for _ in range(3):
            draw(S.HOME_Q if False else rec[-1][1], msg, (20, 130, 50), tag="final")
    rend.close()
    return frames


def main():
    results = {}
    chosen = None
    for cand in BOTTLE_OK_CANDIDATES:
        v, r, rec = run_verifier(cand)
        print("кандидат бутылка", cand, "->", "OK" if r.ok else f"отказ: {r.reason}")
        if r.ok:
            chosen = cand
            break
    assert chosen, "не нашлось положения бутылки, при котором план исполним"
    fr_ok = build_frames(v, r, rec, "Ситуация 1: бутылка далеко от пути")
    results["ok"] = (chosen, r.ok, r.reason)

    v2, r2, rec2 = run_verifier(BOTTLE_BAD)
    print("плохая ситуация: бутылка", BOTTLE_BAD, "->", "OK" if r2.ok else f"отказ: {r2.reason}",
          "(шаг", r2.step + 1, ")")
    assert not r2.ok
    fr_bad = build_frames(v2, r2, rec2, "Ситуация 2: бутылка рядом с коробкой B")

    # --- GIF: слева исполнимо, справа отказ
    n = max(len(fr_ok), len(fr_bad))
    left = [f[0] for f in fr_ok] + [fr_ok[-1][0]] * (n - len(fr_ok))
    right = [f[0] for f in fr_bad] + [fr_bad[-1][0]] * (n - len(fr_bad))
    pil = []
    for a, b in zip(left, right):
        sep = np.full((H, 4, 3), 255, np.uint8)
        pil.append(Image.fromarray(np.hstack([a, sep, b])).convert("P", palette=Image.ADAPTIVE, colors=128))
    durations = [80] * (n - 1) + [3000]
    pil[0].save("two_situations.gif", save_all=True, append_images=pil[1:], duration=durations,
                loop=0, optimize=True)

    # --- PNG: ключевые кадры 2x2
    def pick_tag(frames, tag):
        for img, t in frames:
            if t == tag:
                return img
        raise KeyError(tag)

    row1 = np.hstack([pick_tag(fr_ok, "grasp"), pick_tag(fr_ok, "final")])
    row2 = np.hstack([pick_tag(fr_bad, "start"), pick_tag(fr_bad, "final")])
    Image.fromarray(np.vstack([row1, row2])).save("two_situations.png")
    print("кадров:", len(fr_ok), len(fr_bad), "| gif:", os.path.getsize("two_situations.gif") // 1024, "КБ")


if __name__ == "__main__":
    main()
