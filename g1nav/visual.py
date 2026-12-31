"""Optional live viewer and video exporter. Drawing never advances the controller."""

import shutil
import subprocess
import time

import mujoco as mj
import numpy as np


def mark(scene, goal):
    if scene.ngeom >= scene.maxgeom:
        return
    mj.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mj.mjtGeom.mjGEOM_CYLINDER,
        np.array([0.4, 0.4, 0.003]),
        np.array([*goal, 0.004]),
        np.eye(3).ravel(),
        np.array([0.12, 0.87, 0.52, 0.55], np.float32),
    )
    scene.ngeom += 1


def follow(camera, data):
    camera.lookat[:] = (*data.qpos[:2], 0.62)
    camera.distance = 4.2
    camera.azimuth = 126
    camera.elevation = -24


def play(sim, path):
    model, data = sim.plant.model, sim.plant.data
    camera = mj.MjvCamera()
    if path is None:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(model, data) as viewer:
            last = time.monotonic()

            def show(sim, tick, goal):
                nonlocal last
                if not viewer.is_running():
                    raise SystemExit("Viewer closed")
                with viewer.lock():
                    follow(viewer.cam, data)
                    viewer.user_scn.ngeom = 0
                    mark(viewer.user_scn, goal)
                viewer.sync()
                time.sleep(max(0, last + 0.02 - time.monotonic()))
                last = time.monotonic()

            return sim.run(show)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg for --record")
    width, height = 960, 540
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path.resolve()),
    ]
    with (
        mj.Renderer(model, height, width) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder,
    ):

        def write(sim, tick, goal):
            if tick % 2:
                follow(camera, data)
                renderer.update_scene(data, camera=camera)
                mark(renderer.scene, goal)
                encoder.stdin.write(renderer.render().tobytes())

        result = sim.run(write)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the demo")
        return result
