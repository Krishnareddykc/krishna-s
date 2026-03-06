# gui_app.py
import tkinter as tk
from tkinter import ttk
import threading
import realtime_landmark_predict as rlp


# This file shows a skeleton UI that can run the realtime script in a thread.
# For a production UI you'd want to integrate the video frames into the canvas using PIL and update loop.


class App(tk.Tk):
def __init__(self):
super().__init__()
self.title('Sign Detector')
self.geometry('300x150')
self.label = ttk.Label(self, text='Press Start to run detector')
self.label.pack(pady=10)
self.btn = ttk.Button(self, text='Start', command=self.start_detector)
self.btn.pack(pady=10)
self.stop = False


def start_detector(self):
self.btn.config(state='disabled')
thread = threading.Thread(target=self.run_detector, daemon=True)
thread.start()


def run_detector(self):
# This will run the command-line realtime script which handles its own window.
import subprocess, sys
subprocess.run([sys.executable, 'realtime_landmark_predict.py'])
self.btn.config(state='normal')


if __name__ == '__main__':
app = App()
app.mainloop()