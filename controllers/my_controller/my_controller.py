"""
Autora: Cithia Camila Bravo Marmolejo
NUA: 148241
Materia: Robótica Móvil
Docente: Juan Pablo Ignacio Ramírez Paredes
Semestre: Enero-Junio 2026
"""
### Proyecto 2 
from controller import Robot
import numpy as np
import math
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import time

# SEMILLA ALEATORIA DIFERENTE CADA EJECUCIÓN
random.seed(time.time())

# ==========================
# Variables globales
TIME_STEP = 64
MAX_SPEED = 6.28  # rad/s

# Medidas para el Grid
RESOLUTION = 0.07   # m/celda
INIT_SIZE = 50     # 5x5 m inicial supuestpo

# Estados del mapa (3 estados)
UNKNOWN = -1
FREE = 0
OCC = 1

# Exploración aleatoria
RANDOM_TURN_PROB = 0.2      # Probabilidad más alta de giro aleatorio
RANDOM_TURN_STEPS = (12, 30) # Más rango de pasos para los giros
random_hold = 0 # Cancela los giros aleatorios si se activa evasión
random_dir = 1  # +1 derecha, -1 izquierda

# Evasión robusta
TURN_HOLD_STEPS = 12
turn_hold = 0
turn_dir = 1  # +1 derecha, -1 izquierda

# Mapeo / performance
MAP_LIDAR_STEP = 2

# Paran el robot después de 3 min
unknown_hist = []
free_hist = []
occ_hist = []

STALL_WINDOW_CHECKS = 10
STALL_MIN_NEW_CELLS = 20
STOP_AFTER_STEPS = int(180.0 / (TIME_STEP / 1000.0))  # 3 minutos (≈2812 pasos)
CHECK_EVERY_STEPS = 80
NO_HIT_RANGE = 2.0
# ==========================
# ROBOT + DEVICES
robot = Robot()

left_motor = robot.getDevice('left wheel')
right_motor = robot.getDevice('right wheel')

left_motor.setPosition(float('inf'))
right_motor.setPosition(float('inf'))
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)

# Sensores
lidar = robot.getDevice('lidar')
lidar.enable(TIME_STEP)

gps = robot.getDevice('gps')
gps.enable(TIME_STEP)

compass = robot.getDevice('compass')
compass.enable(TIME_STEP)

# Display
display = robot.getDevice("map_display")
disp_w = display.getWidth()
disp_h = display.getHeight()

# ==========================
# MAPA 
# Iniciamos con todo desconocido
grid = np.full((INIT_SIZE, INIT_SIZE), UNKNOWN, dtype=np.int8)
grid_offset_i = INIT_SIZE // 2
grid_offset_j = INIT_SIZE // 2

free_count_grid = np.zeros((INIT_SIZE, INIT_SIZE), dtype=np.int32)
occ_count_grid = np.zeros((INIT_SIZE, INIT_SIZE), dtype=np.int32)
  
def stop_and_save(reason, x, y):
    """
    Detenemos el robot y guarda el mapa hasta el momento y luego lo muestra
    """   
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    print("STOP:", reason)
    draw_map_on_display(x, y)
    draw_map_matplotlib(x, y)
    np.save("grid.npy", grid)
    # (Opcional) Guarda imagen de display si tu Webots lo permite:
    # display.imageSave(None, "map.png")
    
def get_pose():
    """
    Usamos X y Z del GPS como plano (Y es vertical en muchas escenas Webots).
    """
    pos = gps.getValues()
    north = compass.getValues()
    theta = -math.atan2(north[2], north[0])
    x = float(pos[0])
    y = float(pos[1]) 
    return x, y, float(theta)

def world_to_map(x, y):
    j = int(round(x / RESOLUTION)) + grid_offset_j
    i = int(round(y / RESOLUTION)) + grid_offset_i
    return i, j

def ensure_in_bounds(i, j):
    global grid
    global grid_offset_i, grid_offset_j
    global occ_count_grid, free_count_grid

    H, W = grid.shape

    add_top = max(0, -i)
    add_left = max(0, -j)
    add_bottom = max(0, i - (H - 1))
    add_right = max(0, j - (W - 1))

    if add_top or add_left or add_bottom or add_right:

        new_H = H + add_top + add_bottom
        new_W = W + add_left + add_right

        # =========================
        # GRID PRINCIPAL
        # =========================

        new_grid = np.full(
            (new_H, new_W),
            UNKNOWN,
            dtype=np.int8
        )

        new_grid[
            add_top:add_top + H,
            add_left:add_left + W
        ] = grid

        # =========================
        # GRID OCC
        # =========================

        new_occ = np.zeros(
            (new_H, new_W),
            dtype=np.int32
        )

        new_occ[
            add_top:add_top + H,
            add_left:add_left + W
        ] = occ_count_grid

        # =========================
        # GRID FREE
        # =========================

        new_free = np.zeros(
            (new_H, new_W),
            dtype=np.int32
        )

        new_free[
            add_top:add_top + H,
            add_left:add_left + W
        ] = free_count_grid

        # =========================

        grid = new_grid
        occ_count_grid = new_occ
        free_count_grid = new_free

        grid_offset_i += add_top
        grid_offset_j += add_left

        print(
            "EXPAND:",
            add_top,
            add_left,
            add_bottom,
            add_right,
            "->",
            new_H,
            new_W
        )

def bresenham(i0, j0, i1, j1):
    """Raytracing discreto para marcar FREE a lo largo del rayo."""
    cells = []
    di = abs(i1 - i0)
    dj = abs(j1 - j0)
    si = 1 if i0 < i1 else -1
    sj = 1 if j0 < j1 else -1
    err = di - dj
    i, j = i0, j0
    while True:
        cells.append((i, j))
        if i == i1 and j == j1:
            break
        e2 = 2 * err
        if e2 > -dj:
            err -= dj
            i += si
        if e2 < di:
            err += di
            j += sj
    return cells

# ==========================
# MAPEADO
def update_map(lidar_data, x, y, theta):
    global grid

    max_range = float(lidar.getMaxRange())
    fov = float(lidar.getFov())
    n = len(lidar_data)

    step = max(1, int(MAP_LIDAR_STEP))

    rays = []

    min_i = 999999
    min_j = 999999
    max_i = -999999
    max_j = -999999

    # =========================================
    # PRIMER PASO:
    # calcular TODOS los rayos SIN modificar grid
    # =========================================

    for k in range(0, n, step):

        dist = lidar_data[k]

        angle = 0.0 if n <= 1 else (
            -fov / 2.0 + (k * fov / (n - 1))
        )

        rr = float(dist)

        hit = True

        if math.isinf(rr) or rr >= max_range:
            rr = min(max_range, NO_HIT_RANGE)
            hit = False

        x_end = x + rr * math.cos(theta + angle)
        y_end = y + rr * math.sin(theta + angle)

        i0, j0 = world_to_map(x, y)
        i1, j1 = world_to_map(x_end, y_end)

        min_i = min(min_i, i0, i1)
        min_j = min(min_j, j0, j1)

        max_i = max(max_i, i0, i1)
        max_j = max(max_j, j0, j1)

        rays.append((i0, j0, i1, j1, hit))

    # =========================================
    # EXPANDIR UNA SOLA VEZ
    # =========================================

    ensure_in_bounds(min_i, min_j)
    ensure_in_bounds(max_i, max_j)

    # =========================================
    # RECALCULAR TODO con offsets NUEVOS
    # =========================================

    for k in range(0, n, step):

        dist = lidar_data[k]

        angle = 0.0 if n <= 1 else (
            -fov / 2.0 + (k * fov / (n - 1))
        )

        rr = float(dist)

        hit = True

        if math.isinf(rr) or rr >= max_range:
            rr = min(max_range, NO_HIT_RANGE)
            hit = False

        x_end = x + rr * math.cos(theta + angle)
        y_end = y + rr * math.sin(theta + angle)

        i0, j0 = world_to_map(x, y)
        i1, j1 = world_to_map(x_end, y_end)

        cells = bresenham(i0, j0, i1, j1)

        for (ii, jj) in cells[:-1]:
            free_count_grid[ii, jj] += 1

            if grid[ii, jj] != OCC:
                if free_count_grid[ii, jj] > occ_count_grid[ii, jj]:
                    grid[ii, jj] = FREE
        
        MIN_OCC_DIST = 0.12
        if hit and rr > MIN_OCC_DIST:
            ii, jj = cells[-1]
            occ_count_grid[ii, jj] += 1
            
            if (occ_count_grid[ii, jj] >= 8 and occ_count_grid[ii, jj] > free_count_grid[ii, jj] * 1.5):
                grid[ii, jj] = OCC
# ==========================
# EXPLORACIÓN 
def navigation_better(lidar_data):
    global turn_hold, turn_dir
    global random_hold, random_dir
    ranges = np.array(lidar_data, dtype=float)
    max_range = float(lidar.getMaxRange())
    ranges = np.clip(ranges, 0.0, max_range)
    n = len(ranges)
    right = ranges[:int(0.30 * n)]
    front = ranges[int(0.45 * n):int(0.55 * n)]
    left = ranges[int(0.70 * n):]
    front_min = float(np.min(front)) if len(front) else max_range
    left_mean = float(np.mean(left)) if len(left) else max_range
    right_mean = float(np.mean(right)) if len(right) else max_range

    if turn_hold > 0:
        turn_hold -= 1
        v = 0.25 * MAX_SPEED
        w = 0.70 * MAX_SPEED
        left_speed = v - turn_dir * w
        right_speed = v + turn_dir * w
        return float(np.clip(left_speed, -MAX_SPEED, MAX_SPEED)), float(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

    SAFE = 0.9
    PANIC = 0.55
    if front_min < SAFE:
        random_hold = 0
        turn_dir = -1 if left_mean > right_mean else +1
        turn_hold = TURN_HOLD_STEPS
        v = (-0.10 if front_min < PANIC else 0.10) * MAX_SPEED
        w = 0.85 * MAX_SPEED
        left_speed = v - turn_dir * w
        right_speed = v + turn_dir * w
        return float(np.clip(left_speed, -MAX_SPEED, MAX_SPEED)), float(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

    if random_hold > 0:
        random_hold -= 1
        v = 0.55 * MAX_SPEED
        w = 0.25 * MAX_SPEED
        left_speed = v - random_dir * w
        right_speed = v + random_dir * w
        return float(np.clip(left_speed, -MAX_SPEED, MAX_SPEED)), float(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

    # Probabilidad aumentada de giro aleatorio + rango mayor
    if front_min > 1.5 and random.random() < RANDOM_TURN_PROB:
        random_dir = random.choice([-1, +1])
        random_hold = random.randint(RANDOM_TURN_STEPS[0], RANDOM_TURN_STEPS[1])
        v = 0.55 * MAX_SPEED
        w = 0.30 * MAX_SPEED
        left_speed = v - random_dir * w
        right_speed = v + random_dir * w
        return float(np.clip(left_speed, -MAX_SPEED, MAX_SPEED)), float(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

    v_fast = 0.99 * MAX_SPEED
    v_slow = 0.60 * MAX_SPEED
    front_cap = 3.0
    t = (front_min - SAFE) / (front_cap - SAFE)
    t = float(np.clip(t, 0.0, 1.0))
    v = v_slow + t * (v_fast - v_slow)
    bias = 0.01 * MAX_SPEED
    left_speed = v - bias
    right_speed = v + bias
    return float(np.clip(left_speed, -MAX_SPEED, MAX_SPEED)), float(np.clip(right_speed, -MAX_SPEED, MAX_SPEED))

# ==========================
# DISPLAY
def draw_map_on_display(x, y):
    """
    Dibuja el mapa en el Display de Webots (downsample al tamaño del display).
    UNKNOWN: gris, FREE: blanco, OCC: negro, Robot: rojo.
    """
    H, W = grid.shape
    sx = max(1, W // disp_w)
    sy = max(1, H // disp_h)
    for py in range(disp_h):
        gi = min(H - 1, py * sy)
        for px in range(disp_w):
            gj = min(W - 1, px * sx)
            v = grid[gi, gj]
            if v == UNKNOWN:
                color = 0x7F7F7F  # gris
            elif v == FREE:
                color = 0xFFFFFF  # blanco
            else:
                color = 0x000000  # negro
            display.setColor(color)
            display.drawPixel(px, py)
    i, j = world_to_map(x, y)
    px = int(j // sx)
    py = int(i // sy)
    if 0 <= px < disp_w and 0 <= py < disp_h:
        display.setColor(0xFF0000)
        display.drawPixel(px, py)


plt.ion()
fig, ax = plt.subplots()

ax.set_title("Mapa Ocupación")
ax.set_xlabel("X")
ax.set_ylabel("Y")

cmap = ListedColormap([
    "#7f7f7f",  # UNKNOWN
    "#ffffff",  # FREE
    "#000000"   # OCC
])

img = ax.imshow(
    grid + 1,
    cmap=cmap,
    vmin=0,
    vmax=2,
    origin="upper",
    interpolation="nearest"
)

ax.invert_yaxis()

robot_dot, = ax.plot([], [], "r.")

plt.show(block=False)
plt.pause(0.01)

def update_matplotlib_img_shape_if_needed():
    global img, grid, ax

    if img.get_array().shape != grid.shape:

        img.remove()

        img = ax.imshow(
            grid + 1,
            cmap=cmap,
            vmin=0,
            vmax=2,
            origin="upper",
            interpolation="nearest"
        )

        plt.draw()
        plt.pause(0.001)
        
def draw_map_matplotlib(x, y):
    global img, ax, robot_dot

    update_matplotlib_img_shape_if_needed()

    img.set_data(grid + 1)
    ax.set_xlim(0, grid.shape[1])
    ax.set_ylim(0, grid.shape[0])

    i, j = world_to_map(x, y)
    rx = j
    ry = i 

    robot_dot.set_data([rx], [ry])  # X, Y en matplotlib

    plt.draw()
    plt.pause(0.001)

# ==========================
# LOOP PRINCIPAL
DRAW_EVERY_STEPS = 10
step_count = 0
start_time = time.time()
while robot.step(TIME_STEP) != -1:
    lidar_data = lidar.getRangeImage()
    x, y, theta = get_pose()

    # 1) Mapeo
    update_map(lidar_data, x, y, theta)

    # 2) Mostrar mapa
    if step_count % DRAW_EVERY_STEPS == 0:
        draw_map_on_display(x, y)
        draw_map_matplotlib(x, y)
    
    # 3) Navegamos
    left_speed, right_speed = navigation_better(lidar_data)
    left_motor.setVelocity(left_speed)
    right_motor.setVelocity(right_speed)

    # ==========================
    # CONDICIÓN 1: Parar tras 3 minutos
    elapsed = time.time() - start_time

    if elapsed >= 180:
        stop_and_save(f"Se alcanzaron {elapsed:.1f} segundos.", x, y)
        break

    # ==========================
    # CONDICIÓN 2: Parar si el mapa deja de cambiar
    if step_count % CHECK_EVERY_STEPS == 0:
        H, W = grid.shape
        unique, counts = np.unique(grid, return_counts=True)
        stats = dict(zip(unique.tolist(), counts.tolist()))
        unknown_count = int(stats.get(UNKNOWN, 0))
        free_count = int(stats.get(FREE, 0))
        occ_count = int(stats.get(OCC, 0))
        unknown_hist.append(unknown_count)
        free_hist.append(free_count)
        occ_hist.append(occ_count)
        if len(unknown_hist) > STALL_WINDOW_CHECKS:
            unknown_hist.pop(0)
            free_hist.pop(0)
            occ_hist.pop(0)
        print(
            f"Grid: {H}x{W} celdas | "
            f"size={H*RESOLUTION:.1f}x{W*RESOLUTION:.1f} m | "
            f"UNKNOWN={unknown_count} FREE={free_count} OCC={occ_count}"
        )
        if len(unknown_hist) == STALL_WINDOW_CHECKS:
            unknown_drop = unknown_hist[0] - unknown_hist[-1]
            known_gain = (free_hist[-1] + occ_hist[-1]) - (free_hist[0] + occ_hist[0])
            if known_gain < STALL_MIN_NEW_CELLS and unknown_drop < STALL_MIN_NEW_CELLS:
                stop_and_save(
                    f"Mapa estancado: known_gain={known_gain}, unknown_drop={unknown_drop} "
                    f"en {STALL_WINDOW_CHECKS} checks.",
                    x, y
                )
                break  
    step_count += 1
     

# ==========================
# MANTENER VENTANA ABIERTA AL FINAL
left_motor.setVelocity(0.0)
right_motor.setVelocity(0.0)
print("Simulación detenida. Cierra la ventana del plot para terminar.")
while robot.step(TIME_STEP) != -1:
    plt.pause(0.05)