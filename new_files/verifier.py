"""
Пробная проверка исполнимости плана на модели MuJoCo.

Каскад от дешёвого к дорогому, каждый уровень называет причину отказа:
  1. schema    - действие известно, аргументы нужного типа и числа
  2. grounding - упомянутые объекты и зоны существуют в сцене
  3. symbolic  - предусловия (рука занята / пуста, зона свободна)
  4. geometry  - цель в полигоне, достижима (IK, лимиты суставов),
                 путь руки не пересекает препятствия (контакты MuJoCo)
"""

import re
from dataclasses import dataclass, field

import mujoco
import numpy as np

import scene as S

KNOWN_ACTIONS = {          # действие -> типы аргументов
    "pick": ("name",),
    "place": ("name", "name"),
    "move_to": ("num", "num", "num"),
    "home": (),
}
PATH_STEPS = 40
PREGRASP_CLEARANCE = 0.10


@dataclass
class Verdict:
    ok: bool
    step: int = -1
    action: str = ""
    level: str = ""
    reason: str = ""
    q: np.ndarray = None            # поза руки в момент отказа (для картинки)
    target: np.ndarray = None       # недостижимая цель (для картинки)
    trace: list = field(default_factory=list)


class Verifier:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(S.build_xml())
        self.data = mujoco.MjData(self.model)
        self.tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.lo = self.model.jnt_range[:, 0].copy()
        self.hi = self.model.jnt_range[:, 1].copy()
        self.gname = lambda i: mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)

    # ------------------------------------------------------------ геометрия
    def in_polygon(self, x, y):
        (x0, x1), (y0, y1) = S.POLYGON["x"], S.POLYGON["y"]
        return x0 <= x <= x1 and y0 <= y <= y1

    def solve_ik(self, target, q0):
        """Позиция TCP = target, ось инструмента смотрит вниз. None, если не вышло."""
        j1 = np.arctan2(target[1], target[0])
        rng = np.random.default_rng(0)             # воспроизводимые случайные старты
        seeds = [q0]
        for _ in range(30):
            s0 = rng.uniform(self.lo, self.hi)
            s0[0] = j1 + rng.uniform(-0.5, 0.5)
            seeds.append(s0)
        best = (1e9, None)
        d = mujoco.MjData(self.model)
        down = np.array([0, 0, -1.0])
        for seed in seeds:
            q = np.clip(np.array(seed, float), self.lo, self.hi)
            for _ in range(300):
                d.qpos[:] = q
                mujoco.mj_forward(self.model, d)
                pos = d.site_xpos[self.tcp]
                z = d.site_xmat[self.tcp].reshape(3, 3)[:, 2]
                e_pos = target - pos
                e_rot = np.cross(z, down)
                if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_rot) < 1e-2:
                    return q, 0.0, q
                jp = np.zeros((3, 6)); jr = np.zeros((3, 6))
                mujoco.mj_jacSite(self.model, d, jp, jr, self.tcp)
                jr = (np.eye(3) - np.outer(z, z)) @ jr        # вращение вокруг оси инструмента свободно
                J = np.vstack([jp, jr]); e = np.concatenate([e_pos, e_rot])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
                q = np.clip(q + 0.7 * dq, self.lo, self.hi)   # лимиты суставов зажимают решение
            err = np.linalg.norm(target - d.site_xpos[self.tcp])
            if err < best[0]:
                best = (err, q.copy())
        return None, best[0], best[1]            # не вышло: ошибка и лучшая найденная поза

    def first_collision(self, q_from, q_to, ignore=()):
        """Интерполяция в пространстве суставов; первая пара (рука, препятствие) или None."""
        d = mujoco.MjData(self.model)
        for t in np.linspace(0, 1, PATH_STEPS):
            d.qpos[:] = (1 - t) * q_from + t * q_to
            mujoco.mj_forward(self.model, d)
            for i in range(d.ncon):
                c = d.contact[i]
                a, b = self.gname(c.geom1), self.gname(c.geom2)
                other = b if a.startswith("a_") else a
                if other in ignore or other in ("floor",):
                    continue
                return (a if a.startswith("a_") else b), other, (1 - t) * q_from + t * q_to
        return None

    def sync_objects(self, objects):
        """Положение предметов в модели = текущее состояние сцены."""
        for n, o in S.OBJECTS.items():
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{n}")
            if n in objects:
                x, y = objects[n]
                self.model.body_pos[bid] = [x, y, S.TABLE_TOP_Z + o["h"] / 2]
            else:                                   # предмет в руке или убран
                self.model.body_pos[bid] = [0, 0, -5]
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------ каскад
    def parse(self, plan):
        steps = []
        for i, line in enumerate(plan):
            m = re.fullmatch(r"\s*(\w+)\((.*)\)\s*", line)
            if not m:
                return None, Verdict(False, i, line, "schema", "не разобрать запись шага")
            name, args = m.group(1), [a.strip() for a in m.group(2).split(",") if a.strip()]
            if name not in KNOWN_ACTIONS:
                return None, Verdict(False, i, line, "schema", f"неизвестное действие «{name}»")
            types = KNOWN_ACTIONS[name]
            if len(args) != len(types):
                return None, Verdict(False, i, line, "schema",
                                     f"{name} ждёт {len(types)} арг., получил {len(args)}")
            try:
                args = [float(a) if t == "num" else a for a, t in zip(args, types)]
            except ValueError:
                return None, Verdict(False, i, line, "schema", "аргумент должен быть числом")
            steps.append((name, args, line))
        return steps, None

    def check(self, plan):
        steps, bad = self.parse(plan)                    # уровень 1 для всего плана сразу
        if bad:
            return bad
        objects = {n: o["xy"] for n, o in S.OBJECTS.items()}
        holding, q = None, S.HOME_Q.copy()
        trace = []

        def fail(i, line, level, reason, qf=None):
            return Verdict(False, i, line, level, reason, qf if qf is not None else q, trace)

        for i, (name, args, line) in enumerate(steps):
            self.sync_objects(objects)
            if name == "pick":
                obj = args[0]
                if obj not in S.OBJECTS:
                    return fail(i, line, "grounding", f"объекта «{obj}» нет в сцене")
                if obj == holding:
                    return fail(i, line, "symbolic", f"«{obj}» уже в руке")
                if holding:
                    return fail(i, line, "symbolic", f"рука занята: держит «{holding}»")
                x, y = objects[obj]
                if not self.in_polygon(x, y):
                    return fail(i, line, "geometry", f"«{obj}» вне рабочего полигона")
                h = S.OBJECTS[obj]["h"]
                z_grasp = S.TABLE_TOP_Z + h / 2
                z_pre = S.TABLE_TOP_Z + h + PREGRASP_CLEARANCE
                waypoints = [np.array([x, y, z_pre]), np.array([x, y, z_grasp]),
                             np.array([x, y, z_pre])]          # подвод, захват, отход вверх
                ignore = (obj,)
            elif name == "place":
                obj, zone = args
                if obj not in S.OBJECTS:
                    return fail(i, line, "grounding", f"объекта «{obj}» нет в сцене")
                if zone not in S.ZONES:
                    return fail(i, line, "grounding", f"зоны «{zone}» нет в сцене")
                if holding != obj:
                    return fail(i, line, "symbolic", f"«{obj}» не в руке")
                zx, zy = S.ZONES[zone]
                for other, (ox, oy) in objects.items():
                    if np.hypot(ox - zx, oy - zy) < 0.07:
                        return fail(i, line, "symbolic", f"зона «{zone}» занята: там «{other}»")
                h = S.OBJECTS[obj]["h"]
                z_pre = S.TABLE_TOP_Z + h + PREGRASP_CLEARANCE
                waypoints = [np.array([zx, zy, z_pre]),
                             np.array([zx, zy, S.TABLE_TOP_Z + h / 2]),
                             np.array([zx, zy, z_pre])]        # подвод, постановка, отход вверх
                ignore = ()
            elif name == "move_to":
                x, y, z = args
                if not self.in_polygon(x, y):
                    return fail(i, line, "geometry", f"точка ({x:.2f}; {y:.2f}) вне рабочего полигона")
                if not (S.TABLE_TOP_Z <= z <= S.TABLE_TOP_Z + S.CEILING_ABOVE_TABLE):
                    return fail(i, line, "geometry", "высота вне допустимого диапазона")
                waypoints = [np.array([x, y, z])]
                ignore = ()
            else:  # home
                waypoints = None
                ignore = ()

            if waypoints is None:
                targets_q = [S.HOME_Q.copy()]
            else:
                targets_q = []
                q_seed = q
                for wp in waypoints:
                    sol, err, q_best = self.solve_ik(wp, q_seed)
                    if sol is None:
                        v = fail(i, line, "geometry",
                                 f"точка недостижима (не хватает {err*1000:.0f} мм при вертикальном захвате "
                                 f"с учётом лимитов суставов)", q_best)
                        v.target = wp
                        return v
                    targets_q.append(sol); q_seed = sol

            q_cur = q
            for q_next in targets_q:
                hit = self.first_collision(q_cur, q_next, ignore)
                if hit:
                    arm_part, obst, q_hit = hit
                    return fail(i, line, "geometry",
                                f"столкновение: {arm_part} с «{obst}» на пути", q_hit)
                q_cur = q_next
            q = q_cur

            if name == "pick":
                holding = args[0]; objects.pop(args[0])
            elif name == "place":
                objects[holding] = S.ZONES[args[1]]; holding = None
            q_action = targets_q[1] if len(targets_q) == 3 else q     # поза в момент захвата/постановки
            trace.append((line, q.copy(), q_action.copy()))

        return Verdict(True, trace=trace, q=q)


PLANS = {
    "A. корректный план":                       ["pick(box_a)", "place(box_a, zone_1)", "home()"],
    "B. несуществующий объект":                 ["pick(bottle2)"],
    "C. рука уже занята":                       ["pick(box_a)", "pick(cup)"],
    "D. зона занята стаканом":                  ["pick(box_a)", "place(box_a, zone_2)"],
    "E. неизвестное действие":                  ["pick(box_a)", "throw(box_a, zone_1)"],
    "F. точка вне полигона":                    ["move_to(1.00, 0.00, -0.20)"],
    "G. слишком высоко (потолок зоны)":         ["move_to(0.50, 0.00, 0.30)"],
    "H. объект вплотную к бутылке":             ["pick(box_b)"],
}

if __name__ == "__main__":
    v = Verifier()
    for title, plan in PLANS.items():
        r = v.check(plan)
        if r.ok:
            print(f"{title:44s} OK  ({len(plan)} шаг.)")
        else:
            print(f"{title:44s} ОТКАЗ шаг {r.step+1} [{r.level}] {r.reason}")
