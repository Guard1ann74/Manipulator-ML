"""Картинка из трёх кадров: сцена, успешный захват, отказ из-за столкновения."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import scene as S
from verifier import Verifier

W, H = 640, 480


def font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def shot(v, q, objects_xy, cam, marker=None):
    v.sync_objects(objects_xy)
    d = mujoco.MjData(v.model)
    d.qpos[:] = q
    mujoco.mj_forward(v.model, d)
    r = mujoco.Renderer(v.model, H, W)
    r.update_scene(d, camera=cam)
    if marker is not None:                       # красный шар = цель, до которой не дотянуться
        mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.03, 0, 0]), np.asarray(marker, float),
                            np.eye(3).flatten(), np.array([1, 0, 0, 0.9], dtype=np.float32))
        r.scene.ngeom += 1
    img = r.render().copy()
    r.close()
    return img


def label(img, text, ok=None):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    color = {None: (40, 40, 40), True: (20, 130, 50), False: (190, 40, 40)}[ok]
    dr.rectangle([0, 0, W, 34], fill=(255, 255, 255))
    dr.text((10, 5), text, fill=color, font=font(19))
    return np.array(im)


if __name__ == "__main__":
    v = Verifier()
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.5, 0.05, -0.05]
    cam.distance = 1.9
    cam.azimuth = 300
    cam.elevation = -30
    open("scene.xml", "w").write(S.build_xml())

    all_objs = {n: o["xy"] for n, o in S.OBJECTS.items()}

    # кадр 1: домашняя поза, сцена целиком
    f1 = label(shot(v, S.HOME_Q, all_objs, cam),
               "1. Сцена: полигон (зелёный), зоны (жёлтые)")

    # кадр 2: успешный план A, момент захвата box_a
    rA = v.check(["pick(box_a)", "place(box_a, zone_1)", "home()"])
    _, _, q_grasp = rA.trace[0]
    f2 = label(shot(v, q_grasp, all_objs, cam),
               "2. План A: pick(box_a) - исполним", ok=True)

    # кадр 3: отказ плана H, поза в момент столкновения
    rH = v.check(["pick(box_b)"])
    f3 = label(shot(v, rH.q, all_objs, cam),
                "3. План H: pick(box_b) - столкновение с бутылкой", ok=False)

    # кадр 4: цель выше потолка рабочей зоны (отказ до всякой кинематики)
    rG = v.check(["move_to(0.50, 0.00, 0.30)"])
    f4 = label(shot(v, rG.q, all_objs, cam, marker=[0.5, 0.0, 0.30]),
               "4. План G: цель выше потолка зоны - отказ", ok=False)

    top = np.hstack([f1, f2])
    bot = np.hstack([f3, f4])
    Image.fromarray(np.vstack([top, bot])).save("scene_overview.png")
    print("сохранено scene_overview.png", np.vstack([top, bot]).shape)
