# -*- coding: utf-8 -*-
"""Screen recordings of the KESTREL-B CAE Lab for the demo video (rec\\<key>.mp4, 1920x1080, 30 fps).

Needs: the lab served at LAB_URL, Python with playwright, Microsoft Edge, ffmpeg.
Frames come from the Chrome DevTools screencast (JPEG q90) and are timed by their own timestamps.
Usage:  python rekam_lab.py [rec_fly rec_views ...]
"""
import base64, json, os, shutil, subprocess, sys, time
from playwright.sync_api import sync_playwright

LAB_URL = os.environ.get("LAB_URL", "http://127.0.0.1:8765/")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rec")
W, H = 1920, 1080


def clip_fly(p):
    p.click("#tab-int"); p.wait_for_timeout(800)
    p.select_option("#mode", "mission"); p.wait_for_timeout(300)
    p.click('#cams [data-cam="v3"]'); p.check("#follow"); p.wait_for_timeout(300)
    p.select_option("#spd", "1")
    yield "start"
    p.click("#play")
    p.wait_for_timeout(15500)


def clip_views(p):
    p.click("#tab-int"); p.wait_for_timeout(800)
    p.select_option("#mode", "mission"); p.wait_for_timeout(300)
    p.click('#cams [data-cam="v3"]')
    p.select_option("#spd", "8"); p.click("#play"); p.wait_for_timeout(950)    # skip to ~ t = 7.5 s
    p.select_option("#spd", "1")
    yield "start"
    for cam in ("v3", "iso", "orbit"):           # three views, long enough to read each one
        p.click('#cams [data-cam="%s"]' % cam)
        p.wait_for_timeout(3200)
    p.wait_for_timeout(500)


def clip_pick(p):
    p.click("#tab-s3d"); p.wait_for_timeout(1500)
    yield "start"
    p.click('#stree button[data-s="pick"]')
    p.wait_for_timeout(15500)


def clip_study(p):
    p.click("#tab-s3d"); p.wait_for_timeout(1500)
    for sid in ("blade", "modes", "leg", "grip"):          # solve once so the recorded clicks show results
        p.click('#stree button[data-s="%s"]' % sid)
        p.wait_for_timeout(9000)
    yield "start"
    for sid, dt in (("blade", 4600), ("modes", 4800)):
        p.click('#stree button[data-s="%s"]' % sid)
        p.wait_for_timeout(dt)


def clip_elec(p):
    p.click("#tab-ele"); p.wait_for_timeout(2500)
    for eid in ("pdb_dc", "pdb_th", "fc_dc"):
        p.click('#etree button[data-e="%s"]' % eid)
        p.wait_for_function("document.getElementById('eRun').textContent.trim() === 'Solve'", timeout=120000)
        p.wait_for_timeout(500)
    yield "start"
    for eid, dt in (("pdb_dc", 2500), ("pdb_th", 2500), ("fc_dc", 2500)):
        p.click('#etree button[data-e="%s"]' % eid)
        p.wait_for_timeout(300)
        p.wait_for_function("document.getElementById('eRun').textContent.trim() === 'Solve'", timeout=120000)
        p.mouse.move(700, 500); p.wait_for_timeout(dt // 2)
        p.mouse.move(900, 620); p.wait_for_timeout(dt // 2)


def clip_report(p):
    p.click("#tab-rep"); p.wait_for_timeout(1500)
    yield "start"
    for k in range(70):
        p.mouse.wheel(0, 60)
        p.wait_for_timeout(100)
    p.wait_for_timeout(500)


CLIPS = {"rec_fly": clip_fly, "rec_views": clip_views, "rec_pick": clip_pick,
         "rec_study": clip_study, "rec_elec": clip_elec, "rec_report": clip_report}


def record(br, key, fn):
    tmp = os.path.join(OUT, "_" + key)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    ctx = br.new_context(viewport={"width": int(W / 1.25), "height": int(H / 1.25)}, device_scale_factor=1.25)
    p = ctx.new_page()
    p.goto(LAB_URL)
    p.wait_for_selector("#load", state="hidden", timeout=60000)
    p.wait_for_timeout(1500)
    cdp = ctx.new_cdp_session(p)
    frames = []
    state = {"t0": None}

    def on_frame(ev):
        ts = ev["metadata"]["timestamp"]
        fn_ = os.path.join(tmp, "%06d.jpg" % len(frames))
        with open(fn_, "wb") as f:
            f.write(base64.b64decode(ev["data"]))
        frames.append((ts, fn_))
        try:
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception:
            pass
    cdp.on("Page.screencastFrame", on_frame)
    gen = fn(p)
    next(gen)                                   # set-up done, start capturing
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
    p.wait_for_timeout(300)
    state["t0"] = time.time()
    for _ in gen:
        pass
    cdp.send("Page.stopScreencast")
    p.wait_for_timeout(200)
    ctx.close()
    if len(frames) < 2:
        print("[GAGAL] %s: tidak ada frame" % key)
        return
    # concat list with real durations, then constant 30 fps
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        for i, (ts, fn_) in enumerate(frames):
            d = (frames[i + 1][0] - ts) if i + 1 < len(frames) else 0.5
            f.write("file '%s'\nduration %.4f\n" % (os.path.basename(fn_), max(d, 0.001)))
        f.write("file '%s'\n" % os.path.basename(frames[-1][1]))
    out = os.path.join(OUT, key + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.txt",
                    "-vf", "fps=30,scale=%d:%d,format=yuv420p" % (W, H), "-c:v", "libx264", "-crf", "16",
                    "-preset", "medium", os.path.abspath(out)], cwd=tmp, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("[OK] %s  %d frame, %.1f s" % (out, len(frames), frames[-1][0] - frames[0][0]))


def main(keys):
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="msedge", headless=True, args=[])
        for k in keys or list(CLIPS):
            record(br, k, CLIPS[k])
        br.close()


if __name__ == "__main__":
    main(sys.argv[1:])
