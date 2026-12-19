"""
Набросок сцены стенда для MuJoCo.

ВАЖНО: размеры условные. Рука - обобщённая 6-осевая (по фото похожа на Agilebot,
но точную модель и её кинематику надо взять из документации производителя).
Объекты, стойка камеры и стеллаж расставлены по фото "на глаз".

Система координат: начало в основании робота, ось Z вверх, стол в сторону +X.
"""

import numpy as np

# --- Геометрия стенда (метры) ---------------------------------------------
TABLE_TOP_Z = -0.30
POLYGON = {"x": (0.30, 0.70), "y": (-0.33, 0.33)}   # где разрешено работать
CEILING_ABOVE_TABLE = 0.45                          # потолок рабочей зоны

# имя -> центр (x, y) зоны складывания
ZONES = {
    "zone_1": (0.66, -0.28),
    "zone_2": (0.45, 0.00),   # специально там, где стоит стакан
}

# имя -> параметры предмета на столе
OBJECTS = {
    "box_a":  dict(kind="box", xy=(0.55, -0.20), r=0.03, h=0.06, rgba="0.2 0.4 0.9 1"),
    "box_b":  dict(kind="box", xy=(0.60,  0.22), r=0.03, h=0.06, rgba="0.9 0.25 0.2 1"),
    "bottle": dict(kind="cyl", xy=(0.60,  0.29), r=0.035, h=0.24, rgba="0.2 0.7 0.35 1"),
    "cup":    dict(kind="cyl", xy=(0.45,  0.00), r=0.04, h=0.08, rgba="0.85 0.85 0.85 1"),
}

# Домашняя поза (градусы): инструмент смотрит вниз, рука сложена над полигоном
HOME_Q = np.radians([-12.5, 36.0, 107.0, -143.0, -90, 0])


def _obj_xml(name, o):
    cz = TABLE_TOP_Z + o["h"] / 2
    if o["kind"] == "box":
        geom = f'type="box" size="{o["r"]} {o["r"]} {o["h"]/2}"'
    else:
        geom = f'type="cylinder" size="{o["r"]} {o["h"]/2}"'
    return (f'<body name="obj_{name}" pos="{o["xy"][0]} {o["xy"][1]} {cz}">'
            f'<geom name="{name}" class="obst" {geom} rgba="{o["rgba"]}"/></body>')


def build_xml():
    objs = "\n    ".join(_obj_xml(n, o) for n, o in OBJECTS.items())
    zones = "\n    ".join(
        f'<geom name="{n}" class="vis" type="cylinder" pos="{x} {y} {TABLE_TOP_Z+0.0008}" '
        f'size="0.05 0.0008" rgba="1 0.8 0.1 0.8"/>' for n, (x, y) in ZONES.items())
    px0, px1 = POLYGON["x"]
    py0, py1 = POLYGON["y"]
    pcx, pcy = (px0 + px1) / 2, (py0 + py1) / 2
    phx, phy = (px1 - px0) / 2, (py1 - py0) / 2
    return f"""
<mujoco model="klab_stand_sketch">
  <compiler angle="degree"/>
  <option gravity="0 0 0"/>
  <visual>
    <global offwidth="1280" offheight="800"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.82 0.86 0.92" rgb2="0.97 0.97 0.98" width="512" height="512"/>
  </asset>
  <default>
    <default class="arm"><geom contype="1" conaffinity="0" margin="0.02" rgba="0.72 0.74 0.78 1"/></default>
    <default class="obst"><geom contype="0" conaffinity="1"/></default>
    <default class="vis"><geom contype="0" conaffinity="0"/></default>
  </default>
  <worldbody>
    <light pos="0.5 -1 3" dir="-0.1 0.3 -1" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" class="vis" type="plane" size="3 3 0.1" pos="0 0 -0.8" rgba="0.80 0.78 0.74 1"/>
    <geom name="pedestal" class="vis" type="box" pos="0 0 -0.47" size="0.12 0.12 0.33" rgba="0.62 0.65 0.7 1"/>

    <!-- стол и его ножки (ножки только для вида) -->
    <geom name="table" class="obst" type="box" pos="0.6 0 -0.32" size="0.5 0.5 0.02" rgba="0.13 0.13 0.14 1"/>
    <geom class="vis" type="box" pos="1.05 0.45 -0.56" size="0.025 0.025 0.24" rgba="0.2 0.2 0.2 1"/>
    <geom class="vis" type="box" pos="1.05 -0.45 -0.56" size="0.025 0.025 0.24" rgba="0.2 0.2 0.2 1"/>
    <geom class="vis" type="box" pos="0.15 0.45 -0.56" size="0.025 0.025 0.24" rgba="0.2 0.2 0.2 1"/>
    <geom class="vis" type="box" pos="0.15 -0.45 -0.56" size="0.025 0.025 0.24" rgba="0.2 0.2 0.2 1"/>

    <!-- рабочий полигон и зоны складывания (только визуализация) -->
    <geom name="polygon" class="vis" type="box" pos="{pcx} {pcy} {TABLE_TOP_Z+0.0003}"
          size="{phx} {phy} 0.0003" rgba="0.2 0.8 0.3 0.30"/>
    {zones}

    <!-- стойка с камерой и стеллаж: статические препятствия -->
    <geom name="cam_post" class="obst" type="box" pos="0.95 0.50 0.225" size="0.025 0.025 0.525" rgba="0.55 0.55 0.58 1"/>
    <geom name="cam_beam" class="obst" type="box" pos="0.95 0.30 0.75" size="0.025 0.225 0.02" rgba="0.55 0.55 0.58 1"/>
    <geom name="camera" class="obst" type="box" pos="0.95 0.12 0.70" size="0.03 0.03 0.04" rgba="0.1 0.1 0.1 1"/>
    <geom name="shelf" class="obst" type="box" pos="-0.75 0 0.35" size="0.12 0.6 0.65" rgba="0.6 0.62 0.66 0.55"/>

    <!-- предметы на столе -->
    {objs}

    <!-- рука: 6 вращательных суставов, схема как у UR/Agilebot: j5 вынесен вбок от j4 (вдоль оси j4),
         j6 отходит от конца j5 (вдоль оси j5). Размеры и лимиты УСЛОВНЫЕ (как у UR5e),
         заменить данными из паспорта вашей модели. -->
    <body name="base">
      <geom name="a_base" class="arm" type="cylinder" fromto="0 0 -0.12 0 0 0" size="0.075" rgba="0.80 0.82 0.86 1"/>
      <body name="l1">
        <joint name="j1" axis="0 0 1" range="-170 170"/>
        <geom name="a_j1" class="arm" type="cylinder" fromto="0 0 0 0 0 0.16" size="0.066" rgba="0.14 0.14 0.16 1"/>
        <body name="l2" pos="0 0 0.16">
          <joint name="j2" axis="0 1 0" range="-100 100"/>
          <geom name="a_j2" class="arm" type="cylinder" fromto="0 -0.075 0 0 0.075 0" size="0.068" rgba="0.14 0.14 0.16 1"/>
          <geom name="a_j2cap" class="arm" type="cylinder" fromto="0 0.075 0 0 0.095 0" size="0.058" rgba="0.80 0.82 0.86 1"/>
          <geom name="a_upper" class="arm" type="capsule" fromto="0 0.06 0 0 0.06 0.425" size="0.05" rgba="0.80 0.82 0.86 1"/>
          <body name="l3" pos="0 0.12 0.425">
            <joint name="j3" axis="0 1 0" range="-150 150"/>
            <geom name="a_j3" class="arm" type="cylinder" fromto="0 -0.08 0 0 0.05 0" size="0.06" rgba="0.14 0.14 0.16 1"/>
            <geom name="a_j3cap" class="arm" type="cylinder" fromto="0 0.05 0 0 0.07 0" size="0.052" rgba="0.80 0.82 0.86 1"/>
            <geom name="a_fore" class="arm" type="capsule" fromto="0 -0.055 0 0 -0.055 0.392" size="0.042" rgba="0.80 0.82 0.86 1"/>
            <body name="l4" pos="0 -0.11 0.392">
              <joint name="j4" axis="0 1 0" range="-180 180"/>
              <geom name="a_j4" class="arm" type="cylinder" fromto="0 -0.03 0 0 0.085 0" size="0.048" rgba="0.14 0.14 0.16 1"/>
              <geom name="a_j4cap" class="arm" type="cylinder" fromto="0 -0.05 0 0 -0.03 0" size="0.042" rgba="0.80 0.82 0.86 1"/>
              <geom name="a_w1link" class="arm" type="capsule" fromto="0 0.085 0 0 0.12 0" size="0.04" rgba="0.14 0.14 0.16 1"/>
              <body name="l5" pos="0 0.12 0">
                <joint name="j5" axis="1 0 0" range="-175 175"/>
                <geom name="a_j5" class="arm" type="cylinder" fromto="-0.045 0 0 0.10 0 0" size="0.046" rgba="0.14 0.14 0.16 1"/>
                <geom name="a_j5cap" class="arm" type="cylinder" fromto="-0.065 0 0 -0.045 0 0" size="0.04" rgba="0.80 0.82 0.86 1"/>
                <body name="l6" pos="0.10 0 0" euler="-90 0 0">
                  <joint name="j6" axis="0 0 1" range="-360 360"/>
                  <geom name="a_j6" class="arm" type="cylinder" fromto="0 0 -0.05 0 0 0.03" size="0.043" rgba="0.14 0.14 0.16 1"/>
                  <geom name="a_flange" class="arm" type="cylinder" fromto="0 0 0.03 0 0 0.05" size="0.04" rgba="0.80 0.82 0.86 1"/>
                  <geom name="a_gripper" class="arm" type="box" pos="0 0 0.10" size="0.045 0.03 0.05" rgba="0.2 0.2 0.22 1"/>
                  <geom name="a_finger1" class="arm" type="box" pos="0.03 0 0.17" size="0.007 0.02 0.03" rgba="0.9 0.9 0.92 1"/>
                  <geom name="a_finger2" class="arm" type="box" pos="-0.03 0 0.17" size="0.007 0.02 0.03" rgba="0.9 0.9 0.92 1"/>
                  <site name="tcp" pos="0 0 0.19" size="0.012" rgba="1 0 0 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


if __name__ == "__main__":
    import mujoco
    m = mujoco.MjModel.from_xml_string(build_xml())
    print("OK: тел", m.nbody, "геометрий", m.ngeom, "суставов", m.njnt)
