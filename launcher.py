import subprocess
import time
import os

base_path = os.path.dirname(os.path.abspath(__file__))

print("Starting Gaze Tracker...")
gaze = subprocess.Popen([os.path.join(base_path, "gaze_tracker.exe")])

time.sleep(3)

print("Starting Wheelchair Simulator...")
wheel = subprocess.Popen([os.path.join(base_path, "wheelchair_sim.exe")])

gaze.wait()
wheel.wait()