import math
import time
import mujoco.viewer

L0 = 5.1
L1 = 6.5
L2 = 12.1

def inverse_kinematics(x, y, z):

    if x == 0:
        gamma = 0
    else:
        gamma = math.atan(y/x)
    yShtrih = L0 * math.sin(gamma)
    xShtrih = L0 * math.cos(gamma)

    L3 = math.sqrt((x-xShtrih)*(x-xShtrih) + (y-yShtrih)*(y-yShtrih) + z*z)

    alpha = math.acos((L1*L1 + L3*L3 - L2*L2)/(2 * L1 * L3)) + math.atan(z/ math.sqrt((x-xShtrih)*(x-xShtrih) + (y-yShtrih)*(y-yShtrih)))
    beta = math.acos((L1*L1 + L2*L2 - L3*L3) / (2 * L1 * L2))

    return gamma, alpha, -(math.pi - beta)

# Индексы ног:
#
# 0 - передняя левая
# 1 - средняя левая
# 2 - задняя левая
# 3 - передняя правая
# 4 - средняя правая
# 5 - задняя правая


# Угол, под которым каждая нога прикреплена к корпусу
LEG_ANGLES = [
    45,
    90,
    135,
    -45,
    -90,
    -135
]


# Триподы:
#
# A: передняя левая + задняя левая + средняя правая
# B: средняя левая + передняя правая + задняя правая

TRIPOD_A = [0, 2, 4]
TRIPOD_B = [1, 3, 5]


HOME_X = 12.0
HOME_Z = -10.0

STEP = 4.0
LIFT = 3.0

# Один полный цикл походки, секунд
PERIOD = 2.0

def set_leg(leg_index, forward, z):

    angle = math.radians(LEG_ANGLES[leg_index])

    # forward — движение вдоль мировой оси X робота.
    #
    # Переводим его в локальные X/Y конкретной ноги.

    x = HOME_X + forward * math.cos(angle)
    y = -forward * math.sin(angle)

    q0, q1, q2 = inverse_kinematics(x, y, z)

    joint = leg_index * 3

    # На правых ногах ось первого сустава в XML направлена в -Z,
    # поэтому gamma нужно развернуть по знаку.
    if leg_index >= 3:
        q0 = -q0

    data.qpos[joint] = q0
    data.qpos[joint + 1] = q1
    data.qpos[joint + 2] = q2

def leg_trajectory(phase):

    # phase идёт от 0 до 1

    if phase < 0.5:

        # ==========================================
        # НОГА В ВОЗДУХЕ
        # ==========================================

        p = phase / 0.5

        # Двигаем стопу назад -> вперёд
        forward = -STEP / 2 + STEP * p

        # Поднимаем стопу дугой
        z = HOME_Z + LIFT * math.sin(math.pi * p)

    else:

        # ==========================================
        # УСЛОВНАЯ ОПОРА
        # ==========================================
        #
        # Физики пока нет.
        # Просто двигаем стопу вперёд -> назад.

        p = (phase - 0.5) / 0.5

        forward = STEP / 2 - STEP * p

        z = HOME_Z

    return forward, z
# Загружаем модель
model = mujoco.MjModel.from_xml_path("leg.xml")
data = mujoco.MjData(model)


with mujoco.viewer.launch_passive(model, data) as viewer:

    start = time.time()

    while viewer.is_running():

        t = time.time() - start

        # Общая фаза походки 0...1
        phase = (t % PERIOD) / PERIOD


        # ==========================================
        # TRIPOD A
        # ==========================================

        phase_A = phase

        forward_A, z_A = leg_trajectory(phase_A)

        for leg in TRIPOD_A:
            set_leg(
                leg,
                forward_A,
                z_A
            )


        # ==========================================
        # TRIPOD B
        # ==========================================
        #
        # Сдвиг ровно на половину цикла.

        phase_B = (phase + 0.5) % 1.0

        forward_B, z_B = leg_trajectory(phase_B)

        for leg in TRIPOD_B:
            set_leg(
                leg,
                forward_B,
                z_B
            )


        # Никакой физики.
        # Просто пересчитываем геометрию модели.

        mujoco.mj_forward(model, data)

        viewer.sync()

        time.sleep(0.01)
