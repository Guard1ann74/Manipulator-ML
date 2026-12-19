"""Интерактивный просмотр сцены стенда в MuJoCo viewer с авто-перезагрузкой.

Запуск (из папки new_files):
    ..\.venv\Scripts\python.exe view.py

Правишь scene.py и сохраняешь -> модель пересобирается сама, окно открывается
с новой сценой (камера возвращается в стартовый ракурс).

Управление мышью: ЛКМ — вращение, колесо/ПКМ — масштаб, СКМ — сдвиг.
Закрыть: Esc, крестик или Ctrl+C в консоли.
"""

import importlib
import os
import time

import mujoco
import mujoco.viewer

from old_files import scene as S

SCENE_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene.py")
POLL_SEC = 0.3          # как часто проверять mtime scene.py
DEBOUNCE_SEC = 0.3      # пауза после сохранения, чтобы файл успел записаться

# стартовый ракурс камеры
LOOKAT = [0.5, 0.05, -0.05]
DISTANCE = 1.9
AZIMUTH = 300.0
ELEVATION = -30.0


def build():
    """Пересобрать модель из scene.py (с перечитыванием модуля)."""
    importlib.reload(S)
    model = mujoco.MjModel.from_xml_string(S.build_xml())
    data = mujoco.MjData(model)
    data.qpos[:] = S.HOME_Q
    mujoco.mj_forward(model, data)
    return model, data


def open_viewer(model, data):
    handle = mujoco.viewer.launch_passive(model, data)
    handle.cam.lookat[:] = LOOKAT
    handle.cam.distance = DISTANCE
    handle.cam.azimuth = AZIMUTH
    handle.cam.elevation = ELEVATION
    handle.sync()
    return handle


def main():
    model, data = build()
    handle = open_viewer(model, data)
    print("Сцена открыта. Правь scene.py и сохраняй — окно пересоберётся. Esc — выход.")

    mtime = os.path.getmtime(SCENE_PY)
    try:
        while handle.is_running():
            time.sleep(POLL_SEC)
            try:
                t = os.path.getmtime(SCENE_PY)
            except OSError:
                continue
            if t == mtime:
                continue

            mtime = t
            time.sleep(DEBOUNCE_SEC)
            try:
                model, data = build()
            except Exception as e:                       # ошибка в scene.py
                print(f"[!] scene.py не собрался: {type(e).__name__}: {e}")
                print("    правка проигнорирована, показываю старую сцену")
                continue

            print("[+] scene.py изменился — пересобираю сцену")
            handle.close()
            handle = open_viewer(model, data)
    except KeyboardInterrupt:
        pass
    finally:
        handle.close()


if __name__ == "__main__":
    main()
