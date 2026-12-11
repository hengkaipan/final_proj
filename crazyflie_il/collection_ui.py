"""Local Crazyflie collection console. Opening the window does not connect or arm."""

import argparse
import json
import os
import subprocess
import sys
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from crazyflie_il import keyboard_control_IL as flight


def demos_in(folder):
    rows = []
    for number in flight.get_existing_trials(folder):
        path = folder / f"trial_{number:02d}"
        if path.is_symlink() or not (path / "data_log.json").is_file():
            continue
        try:
            meta = json.loads((path / "metadata.json").read_text())
            frames, duration = int(meta["total_timesteps"]), float(meta["duration"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if frames > 0 and duration > 0:
            rows.append((path.name, frames, duration))
    return rows


def delete_demo(folder, name):
    if name not in {row[0] for row in demos_in(folder)}:
        raise ValueError("Choose a saved local demo.")
    archive = folder / ".deleted"
    archive.mkdir(exist_ok=True)
    target = archive / name
    if target.exists():
        target = archive / f"{name}_{time.time_ns()}"
    (folder / name).rename(target)


class Connection:
    """Radio worker. The controller owns all flight commands; Tk owns key events."""

    def __init__(self, folder, channel, camera, crop, on_demo):
        self.folder, self.channel, self.camera, self.crop = folder, channel, camera, crop
        self.on_demo = on_demo
        self.stop = Event()
        self.heartbeat = time.monotonic()
        self.recorder = None
        self.controller = None
        self.status = "Opening receiver"
        self.error = None
        self.thread = Thread(target=self.run, daemon=True)

    def is_alive(self):
        return not self.stop.is_set() and time.monotonic() - self.heartbeat < 1.5

    def close(self):
        self.stop.set()
        pilot = self.controller
        if pilot:
            pilot.pressed_keys.clear()
            pilot.land_requested.set()

    def run(self):
        cam_thread = None
        try:
            rec = flight.ImitationLearningDataCollector(self.folder, camera=self.camera,
                                                        crop=self.crop, preview=True)
            self.recorder = rec

            def capture():
                try:
                    flight.collection_loop(rec)
                finally:
                    rec.cleanup()

            cam_thread = Thread(target=capture, daemon=True)
            cam_thread.start()
            self.status = f"Connecting to radio channel {self.channel}"
            flight.cflib.crtp.init_drivers()
            with flight.SyncCrazyflie(f"radio://0/{self.channel}/2M", cf=flight.Crazyflie()) as scf:
                def lost_link(uri, reason):
                    self.error = f"Radio connection lost: {reason}"
                    self.close()

                scf.cf.connection_lost.add_callback(lost_link)
                self.status = "Keep drone flat · estimator settling"
                flight.set_PID_controller(scf, self.stop)
                with flight.flight_telemetry(scf, rec) as poses:
                    while self.is_alive():
                        controller = flight.KeyboardDroneWithLogging(
                            flight.FlightMotionCommander(scf), scf.cf, rec, poses,
                            auto_record=False, on_demo=self.on_demo)
                        self.controller = controller
                        controller.run(self)
                        self.controller = None
                        if controller.emergency.is_set():
                            break
        except Exception as exc:
            if not self.stop.is_set():
                self.error = str(exc)
        finally:
            self.controller = None
            if self.recorder:
                self.recorder.stop_thread()
            if cam_thread:
                cam_thread.join(2)
            self.status = "Disconnected"


BG = "#e9edea"
INK = "#192d29"
PINE = "#194c42"
MUTED = "#49615a"
PAPER = "#fafbf7"
FONT = "Helvetica Neue"
MOVEMENT = {"w", "a", "s", "d", "q", "e", "space", "c"}


class Console:
    def __init__(self, root, folder):
        self.root, self.folder = root, folder
        self.conn = None
        self.closing = False
        self.events = SimpleQueue()
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.analysis = ThreadPoolExecutor(max_workers=1)
        self.analyzing = set()
        self.writing = 0
        self.last_frame = None
        self.image = None
        self.held = set()
        self.pending_releases = {}
        self.buttons = {}
        self.channel = tk.StringVar(value="1")
        self.camera = tk.StringVar(value="0")
        self.crop = tk.StringVar(value="110")
        self.phase = tk.StringVar(value="Disconnected")
        self.rec_status = tk.StringVar(value="Recording off")
        self.input_hint = tk.StringVar(value="Hold keys or buttons to move")
        self.note = tk.StringVar(value="Connect the receiver and Crazyradio, then choose Connect.")
        self.count = tk.StringVar()
        root.title("Crazyflie • Collection console")
        root.geometry("1000x730")
        root.minsize(900, 655)
        root.configure(bg=BG)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 12))
        style.configure("TButton", padding=(9, 7), background=PAPER, foreground=INK)
        style.configure("Primary.TButton", background=PINE, foreground="white")
        style.map("Primary.TButton", foreground=[("disabled", "#768681")],
                  background=[("disabled", "#dbe3df"), ("active", "#246151")])
        style.configure("Stop.TButton", foreground="#9c342b")
        style.configure("Treeview", rowheight=24, background=PAPER, fieldbackground=PAPER)
        top = tk.Frame(root, bg=INK, padx=20, pady=12)
        top.pack(fill="x")
        tk.Label(top, text="Crazyflie  /  Collection", bg=INK, fg="white",
                 font=(FONT, 23, "bold")).pack(side="left")
        tk.Label(top, textvariable=self.phase, bg=INK, fg="#b9ead9", font=(FONT, 14)).pack(side="right")
        setup = tk.Frame(root, bg=BG, padx=18, pady=8)
        setup.pack(fill="x")
        self.inputs = []
        for name, var, width in [("Radio channel", self.channel, 4), ("Camera", self.camera, 25), ("Top crop (px)", self.crop, 5)]:
            self.label(setup, name, BG).pack(side="left", padx=(0, 5))
            widget = ttk.Combobox(setup, textvariable=var, width=width) if name == "Camera" else ttk.Entry(setup, textvariable=var, width=width)
            widget.pack(side="left", padx=(0, 12))
            self.inputs.append(widget)
        self.button(setup, "refresh", "Refresh", self.refresh_cameras).pack(side="left")
        self.button(setup, "connect", "Connect", self.connect, "Primary").pack(side="right")
        body = tk.Frame(root, bg=BG, padx=16)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        camera_box = tk.Frame(body, bg="#14211f")
        camera_box.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.preview = tk.Label(camera_box, text="Camera preview", bg="#14211f", fg="#afc6bd", font=(FONT, 18))
        self.preview.place(relx=.5, rely=.5, anchor="center")
        self.label(camera_box, variable=self.rec_status, bg=INK, fg="white").place(x=10, y=10)
        controls = tk.Frame(body, bg=PAPER, padx=14, pady=8)
        controls.grid(row=0, column=1, sticky="nsew")
        self.label(controls, "Flight controls", PAPER, size=16, bold=True).pack(anchor="w")
        line = tk.Frame(controls, bg=PAPER)
        line.pack(fill="x", pady=(5, 4))
        self.button(line, "takeoff", "Take off", lambda: self.action("u"), "Primary").pack(side="left", expand=True, fill="x")
        self.button(line, "land", "Land  ·  L", lambda: self.action("l")).pack(side="left", expand=True, fill="x")
        self.button(controls, "return", "Return to start + land  ·  R", lambda: self.action("r")).pack(fill="x")
        self.button(controls, "cut", "Cut motors  ·  Esc", lambda: self.action("escape"), "Stop").pack(fill="x", pady=(3, 6))
        self.label(controls, bg=PAPER, size=12, bold=True, variable=self.input_hint).pack(anchor="w")
        pad = tk.Frame(controls, bg=PAPER)
        pad.pack(fill="x", pady=3)
        self.pad = []
        for row, col, key, label in [(0, 1, "w", "W  ↑"), (1, 0, "a", "A  ←"), (1, 1, "s", "S  ↓"), (1, 2, "d", "D  →")]:
            b = ttk.Button(pad, text=label, width=6, takefocus=False)
            b.grid(row=row, column=col, sticky="ew")
            pad.columnconfigure(col, weight=1)
            b.bind("<ButtonPress-1>", lambda e, k=key: self.move(k, True))
            b.bind("<ButtonRelease-1>", lambda e, k=key: self.move(k, False))
            b.bind("<Leave>", lambda e, k=key: self.move(k, False))
            self.pad.append(b)
        self.label(controls, "Q / E   Turn     Space / C   Up / down", PAPER).pack(anchor="w")
        self.button(controls, "start", "Start recording", lambda: self.record(True), "Primary").pack(fill="x", pady=(8, 2))
        self.button(controls, "end", "End recording + save", lambda: self.record(False)).pack(fill="x")
        library = tk.Frame(root, bg=BG, padx=18)
        library.pack(fill="x", pady=(7, 0))
        self.label(library, variable=self.count, bg=BG, size=16, bold=True).pack(side="left")
        self.button(library, "delete", "Delete selected", self.delete).pack(side="right")
        self.button(library, "open", "Open demo", self.open_demo).pack(side="right", padx=5)
        self.table = ttk.Treeview(root, columns=("name", "frames", "duration", "rate"), show="headings",
                                  height=3, selectmode="browse")
        for key, title in zip(self.table["columns"], ["Demo", "Frames", "Duration", "Mean rate"]):
            self.table.heading(key, text=title)
            self.table.column(key, anchor="center", width=100)
        self.table.pack(fill="x", padx=18, pady=(5, 2))
        self.label(root, variable=self.note, bg=BG, fg=MUTED).pack(fill="x", padx=18, pady=(3, 7))
        # First bindtag prevents Space from both climbing and activating a focused button.
        def bind_keys(widget):
            widget.bindtags(("PilotKeys", *widget.bindtags()))
            for child in widget.winfo_children():
                bind_keys(child)
        bind_keys(root)
        root.bind_class("PilotKeys", "<KeyPress>", self.key_down)
        root.bind_class("PilotKeys", "<KeyRelease>", self.key_up)
        root.bind("<FocusOut>", lambda e: root.after_idle(self.check_focus))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_cameras()
        self.refresh_demos()
        self.tick()

    @staticmethod
    def label(parent, text="", bg=BG, fg=INK, size=12, bold=False, variable=None):
        return tk.Label(parent, text=text, textvariable=variable, bg=bg, fg=fg, anchor="w",
                        font=(FONT, size, "bold" if bold else "normal"))

    def button(self, parent, name, label, command, style=None):
        button = ttk.Button(parent, text=label, command=command, takefocus=False,
                            style=f"{style}.TButton" if style else "TButton")
        self.buttons[name] = button
        return button

    def refresh_cameras(self):
        devices = []
        enum = getattr(cv2.videoio_registry, "enumerateDevices", None)
        if enum:
            try:
                devices = [f"{d.cam_idx} · {d.cam_name}" for d in enum(cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY)]
            except cv2.error:
                pass
        self.inputs[1].configure(values=devices)
        receivers = [d for d in devices if any(n in d.lower() for n in ("usb2.0 pc camera", "skydroid"))]
        if receivers:
            self.camera.set(receivers[0])
        elif devices:
            self.camera.set("")
            self.note.set("Receiver not identified. Plug it in and refresh, or select its camera index.")

    def refresh_demos(self):
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        rows = demos_in(self.folder)
        for name, n, duration in reversed(rows):
            self.table.insert("", "end", iid=name, values=(name, n, f"{duration:.1f} s", f"{n/duration:.1f} Hz"))
        self.count.set(f"Saved demos  ·  {len(rows)}")
        if rows:
            self.table.selection_set(selected[0] if selected and self.table.exists(selected[0]) else rows[-1][0])

    def connect(self):
        if self.conn:
            self.conn.close()
            return
        try:
            cam = int(self.camera.get().split("·")[0].strip())
            ch, crop = int(self.channel.get()), int(self.crop.get())
            if not (cam >= 0 and 0 <= ch <= 125 and 0 <= crop < 480):
                raise ValueError
        except ValueError:
            self.note.set("Choose the receiver camera, radio channel 0–125, and a crop between 0 and 479.")
            return
        self.note.set("Keep the drone flat. Confirm the live view before takeoff.")
        self.conn = Connection(self.folder, ch, cam, crop, self.submit_demo)
        self.conn.thread.start()
        self.root.focus_set()
        self.sync_controls()

    def submit_demo(self, demo):
        self.events.put(("saving", demo.directory))
        def write():
            try:
                demo.save()
                self.events.put(("saved", demo.directory))
            except Exception as exc:
                self.events.put(("save_error", f"Save failed for {demo.directory.name}: {exc}"))
        self.writer.submit(write)

    def analyze(self, path):
        try:
            env = dict(os.environ, MPLBACKEND="Agg")
            subprocess.run([sys.executable, "-m", "crazyflie_il.analyze_il_data", str(path)],
                           check=True, env=env)
            self.events.put(("analyzed", path))
        except Exception as exc:
            self.events.put(("analysis_error", (path, str(exc))))

    def open_demo(self):
        selection = self.table.selection()
        if selection:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.folder / selection[0])])

    def delete(self):
        selection = self.table.selection()
        if selection and self.allowed_delete():
            name = selection[0]
            if messagebox.askyesno("Delete demo", f"Remove {name} from the dataset? Its files will move to the .deleted folder.", parent=self.root):
                try:
                    delete_demo(self.folder, name)
                    self.note.set(f"{name} moved to .deleted.")
                except (OSError, ValueError) as exc:
                    self.note.set(str(exc))
                self.refresh_demos()

    @property
    def pilot(self):
        return self.conn.controller if self.conn else None

    def allowed_delete(self):
        sel = self.table.selection()
        p = self.pilot
        return bool(sel and self.folder / sel[0] not in self.analyzing and
                    (self.conn is None or p and p.phase == "Ready" and not p.takeoff_requested.is_set()))

    def action(self, key):
        p = self.pilot
        if not p:
            return
        if key == "u":
            if not self.ready_to_fly():
                return
        if key == "r" and p.phase != "Flying":
            return
        if key == "escape" and not p.takeoff_requested.is_set():
            return
        p.press(key)
        self.root.focus_set()

    def record(self, start):
        p = self.pilot
        if p and self.phase_name() == "Flying":
            if start:
                p.record_wanted.set()
            else:
                p.record_wanted.clear()
            self.root.focus_set()

    def move(self, key, down):
        p = self.pilot
        if p:
            if down and self.phase_name() == "Flying":
                p.press(key)
            else:
                p.pressed_keys.discard(key)
        return "break"

    def key_down(self, event):
        key = event.keysym.lower()
        if self.conn is None or key not in MOVEMENT | {"u", "r", "l", "escape"}:
            return
        pending = self.pending_releases.pop(key, None)
        if pending:
            self.root.after_cancel(pending)
        if key not in self.held:
            self.held.add(key)
            if key in MOVEMENT:
                self.move(key, True)
            else:
                self.action(key)
        return "break"

    def key_up(self, event):
        key = event.keysym.lower()
        if key in self.held and key not in self.pending_releases:
            def release():
                self.pending_releases.pop(key, None)
                self.held.discard(key)
                self.move(key, False)
            self.pending_releases[key] = self.root.after_idle(release)
            return "break"

    def check_focus(self):
        if self.root.focus_displayof() is None:
            for callback in self.pending_releases.values():
                self.root.after_cancel(callback)
            self.pending_releases.clear()
            self.held.clear()
            p = self.pilot
            if p:
                p.pressed_keys.clear()

    def fresh_frame(self):
        rec = self.conn.recorder if self.conn else None
        return rec is not None and rec.has_fresh_frame()

    def ready_to_fly(self):
        p = self.pilot
        if not p or self.phase_name() != "Ready" or not self.fresh_frame():
            return False
        try:
            p.poses.read()
        except RuntimeError:
            return False
        return True

    def phase_name(self):
        if self.conn is None:
            return "Disconnected"
        p = self.pilot
        if p and p.emergency.is_set():
            return "Motor cut requested"
        if p and p.phase in ("Landing", "Landed"):
            return p.phase
        if self.conn.stop.is_set():
            return "Disconnecting"
        if p and p.land_requested.is_set():
            return "Landing"
        if p and p.return_requested.is_set():
            return "Returning"
        return p.phase if p else self.conn.status

    def sync_controls(self):
        state = self.phase_name()
        self.phase.set(state)
        active = state == "Flying"
        p = self.pilot
        airborne = bool(p and p.takeoff_requested.is_set() and p.phase != "Landed")
        self.input_hint.set("Click console to use keys" if self.conn and self.root.focus_displayof() is None
                            else "Hold keys or buttons to move")
        rec = self.conn.recorder if self.conn else None
        recording = bool(rec and rec.collecting)
        trial = rec.session_dir if recording else None
        self.rec_status.set(f"● REC    {trial.name}    {rec.frame_count} frames" if trial else "Recording off")
        self.buttons["connect"].configure(text="Disconnect" if self.conn else "Connect")
        enabled = dict(refresh=self.conn is None, connect=not airborne and not self.closing,
                       takeoff=self.ready_to_fly(), land=airborne, cut=airborne,
                       start=active and not recording, end=active and recording, **{"return": active},
                       open=bool(self.table.selection()), delete=self.allowed_delete())
        for name, value in enabled.items():
            self.buttons[name].state(["!disabled" if value else "disabled"])
        for b in self.pad:
            b.state(["!disabled" if active else "disabled"])
        for w in self.inputs:
            w.configure(state="disabled" if self.conn else "normal")

    def tick(self):
        if self.conn:
            self.conn.heartbeat = time.monotonic()
            if not self.conn.thread.is_alive():
                self.note.set(self.conn.error or "Disconnected.")
                self.conn = None
                self.last_frame = self.image = None
                self.preview.configure(image="", text="Camera preview")
            elif self.fresh_frame():
                stamp, frame = self.conn.recorder.latest_frame
                if stamp != self.last_frame:
                    self.last_frame = stamp
                    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    img.thumbnail((max(1, self.preview.master.winfo_width()), max(1, self.preview.master.winfo_height())))
                    self.image = ImageTk.PhotoImage(img)
                    self.preview.configure(image=self.image, text="")
            elif self.conn.recorder:
                self.preview.configure(image="", text=self.conn.recorder.capture_error or "Waiting for receiver frames")
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "saving":
                self.writing += 1
            elif kind == "saved":
                self.writing -= 1
                self.analyzing.add(value)
                self.refresh_demos()
                self.note.set(f"Saved {value.name}. Preparing replay and plots.")
                self.analysis.submit(self.analyze, value)
            elif kind == "analyzed":
                self.analyzing.discard(value)
                self.note.set(f"{value.name} ready to review.")
            elif kind == "analysis_error":
                path, err = value
                self.analyzing.discard(path)
                self.note.set(f"{path.name} saved. Analysis failed: {err}")
            elif kind == "save_error":
                self.writing -= 1
                self.note.set(value)
        if self.closing and self.conn is None and not self.writing:
            self.writer.shutdown(wait=True)
            self.analysis.shutdown(wait=False)
            self.root.destroy()
            return
        self.sync_controls()
        self.root.after(75, self.tick)

    def close(self):
        self.closing = True
        if self.conn:
            self.conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=flight.DATA_DIR)
    args = parser.parse_args()
    root = tk.Tk()
    Console(root, args.out.resolve())
    root.mainloop()


if __name__ == "__main__":
    main()
