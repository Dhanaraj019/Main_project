import pyglet
from pyglet.gl import *
from OpenGL.GLU import *
import trimesh
import numpy as np
import socket
import math
import sys
import os

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)

# ---------------- UDP Receiver ----------------
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", 9999))
sock.setblocking(False)
current_command = "STOP"

# ---------------- Load GLB Model ----------------
scene = trimesh.load(resource_path("wheelchair.glb"))

if isinstance(scene, trimesh.Scene):
    mesh = trimesh.util.concatenate(
        tuple(scene.geometry.values())
    )
else:
    mesh = scene

# -------- Center & Normalize Model --------
mesh.apply_translation(-mesh.centroid)
scale = 1.0 / max(mesh.extents)
mesh.apply_scale(scale * 2.0)

vertices = np.array(mesh.vertices, dtype=np.float32)
faces = np.array(mesh.faces, dtype=np.int32)

# ---------------- Motion State ----------------
pos_x, pos_z = 0.0, 0.0
rotation_y = 0.0

MOVE_SPEED = 0.05
ROTATE_SPEED = 2.0

# ---------------- Create Window ----------------
window = pyglet.window.Window(
    1000, 700,
    "Eye-Gaze Controlled Wheelchair – Phase 2.3",
    resizable=True
)

glEnable(GL_DEPTH_TEST)
glEnable(GL_LIGHTING)
glEnable(GL_LIGHT0)
glEnable(GL_COLOR_MATERIAL)

# ---------------- Light Setup ----------------
glLightfv(GL_LIGHT0, GL_POSITION, (GLfloat * 4)(3, 5, 5, 1))
glLightfv(GL_LIGHT0, GL_DIFFUSE, (GLfloat * 4)(1, 1, 1, 1))

# ---------------- Camera ----------------
def setup_camera():
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, window.width / window.height, 0.1, 100)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    gluLookAt(
        pos_x, 3, pos_z + 6,
        pos_x, 0, pos_z,
        0, 1, 0
    )

# ---------------- Motion Update (LOW LATENCY) ----------------
def update_motion(dt):
    global pos_x, pos_z, rotation_y, current_command

    # 🔥 FLUSH ALL OLD PACKETS – KEEP ONLY LATEST
    while True:
        try:
            data, _ = sock.recvfrom(1024)
            current_command = data.decode()
        except BlockingIOError:
            break

    # -------- Apply Motion --------
    if current_command == "LEFT LOOK":
        rotation_y += ROTATE_SPEED

    elif current_command == "RIGHT LOOK":
        rotation_y -= ROTATE_SPEED

    elif current_command == "FORWARD LOOK":
        rad = math.radians(rotation_y)
        pos_x -= MOVE_SPEED * math.sin(rad)
        pos_z += MOVE_SPEED * math.cos(rad)

    # CLOSE LOOK / NO EYE → STOP (do nothing)

# ---------------- Draw Ground ----------------
def draw_ground():
    glDisable(GL_LIGHTING)
    glColor3f(0.3, 0.3, 0.3)
    glBegin(GL_QUADS)
    glVertex3f(-10, -1, -10)
    glVertex3f(-10, -1, 10)
    glVertex3f(10, -1, 10)
    glVertex3f(10, -1, -10)
    glEnd()
    glEnable(GL_LIGHTING)

# ---------------- Draw ----------------
@window.event
def on_draw():
    window.clear()
    setup_camera()

    draw_ground()

    glPushMatrix()
    glTranslatef(pos_x, 0, pos_z)
    glRotatef(rotation_y, 0, 1, 0)

    glColor3f(0.8, 0.8, 0.8)
    glBegin(GL_TRIANGLES)
    for face in faces:
        for idx in face:
            glVertex3f(*vertices[idx])
    glEnd()

    glPopMatrix()

# ---------------- Run (FASTER LOOP) ----------------
pyglet.clock.schedule_interval(update_motion, 1/120)
pyglet.app.run()
