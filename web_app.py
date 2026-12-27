"""Phone interface for the car: live picture, START and STOP.

    python web_app.py --seconds 60

The car's Wi-Fi may accept only one device. Then keep the laptop on the car's
Wi-Fi, connect the phone to the laptop with its USB cable, turn on the phone's
hotspot (USB tethering) and open the printed address on the phone.
The driving code is drive_final.py, unchanged: START is its key "1" and STOP is
its SPACE key. The keyboard of the laptop keeps working and always wins.
If the phone goes away during a run (locked, out of range), the car stops.
"""
import argparse
import json
import os
import secrets
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2 as cv
import numpy as np

import drive_final as car

LOST_PHONE = 1.5          # seconds without a sign of life before the car stops
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Amazing Race</title><style>
body{margin:0;background:#14181c;color:#f2f2f2;font:18px system-ui,sans-serif;text-align:center}
img{width:100%;max-width:800px;display:block;margin:0 auto;background:#000;aspect-ratio:16/9}
p{margin:14px;min-height:1.4em}
button{width:44%;max-width:300px;height:92px;margin:6px 1%;border:0;border-radius:14px;
font:700 26px system-ui,sans-serif;color:#fff}
#go{background:#1c7c45}#halt{background:#c62f2f}button:disabled{opacity:.35}
</style></head><body>
<img id="view" alt="Live picture from the car">
<p id="status">Connecting...</p>
<button id="go">START</button><button id="halt">STOP</button>
<script>
const k=new URLSearchParams(location.search).get('k')||'',s=document.getElementById('status'),
go=document.getElementById('go'),halt=document.getElementById('halt');
document.getElementById('view').src='/video?k='+encodeURIComponent(k);
const send=a=>fetch('/'+a+'?k='+encodeURIComponent(k),{method:'POST'});
go.onclick=()=>send('start');halt.onclick=()=>send('stop');
async function beat(){
  try{const r=await fetch('/status?k='+encodeURIComponent(k),{cache:'no-store'});
      if(!r.ok)throw 0;const d=await r.json();s.textContent=d.text;go.disabled=d.running}
  catch(e){s.textContent='No connection to the laptop';go.disabled=true}
  setTimeout(beat,300)}
beat();
</script></body></html>"""


class Remote:
    """Carries the picture out of the driving loop and the buttons into it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg, self.number = None, 0
        self.key = None
        self.running = self.by_phone = self.quit = False
        self.seen = 0.0
        self.last_run = ''
        self.show, self.wait = cv.imshow, cv.waitKey
        self.run_test, self.visible = car.run_test, cv.getWindowProperty

    def install(self):
        cv.imshow, cv.waitKey = self.imshow, self.wait_key
        cv.getWindowProperty = self.window
        car.run_test = self.drive

    def imshow(self, title, img):
        self.show(title, img)
        self.number += 1
        if self.number % 3 == 0:                      # enough for a phone
            ok, jpeg = cv.imencode('.jpg', img, [cv.IMWRITE_JPEG_QUALITY, 60])
            if ok:
                self.jpeg = jpeg.tobytes()

    def wait_key(self, ms=0):
        key = self.wait(ms)
        if key != -1 and key & 255 != 255:            # the laptop goes first
            if key & 255 in (27, 81, 113) or key & 255 == 32 and not self.running:
                self.quit = True
            if key & 255 == ord('1'):
                self.by_phone = False
            return key
        if self.running and self.by_phone and time.monotonic() - self.seen > LOST_PHONE:
            return 32
        with self.lock:
            key, self.key = self.key, None
        if key == 'stop' and self.running:
            return 32
        if key == 'start' and not self.running:
            self.by_phone = True
            return ord('1')                           # ignored unless the car is READY
        return -1

    def window(self, *args):
        value = self.visible(*args)
        if value < 1:
            self.quit = True
        return value

    def drive(self, sock, readings, cancel, report, *rest):
        self.running = True
        try:
            self.run_test(sock, readings, cancel, report, *rest)
        finally:
            self.running = self.by_phone = False
            self.last_run = report[0] if report else 'stopped'

    def text(self):
        if self.jpeg is None:
            return 'Waiting for the car camera...'
        if self.running:
            return 'Driving'
        return ('Last run: ' + self.last_run) if self.last_run else 'Press START when the picture says READY'


def handler(remote, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed(self):
            given = parse_qs(urlparse(self.path).query).get('k', [''])[0]
            if secrets.compare_digest(given.encode(), token.encode()):
                return True
            self.send_error(403)
            return False

        def reply(self, body, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if not self.allowed():
                return
            if path == '/':
                self.reply(PAGE.encode(), 'text/html; charset=utf-8')
            elif path == '/status':
                remote.seen = time.monotonic()
                self.reply(json.dumps(dict(running=remote.running, text=remote.text())).encode(), 'application/json')
            elif path == '/video':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                last = None
                try:
                    while not remote.quit:
                        jpeg = remote.jpeg
                        if jpeg is not None and jpeg is not last:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                             + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                            last = jpeg
                        time.sleep(.05)
                except OSError:
                    pass                              # the phone closed the page
            else:
                self.send_error(404)

        def do_POST(self):
            action = urlparse(self.path).path.strip('/')
            if not self.allowed():
                return
            if action not in ('start', 'stop'):
                return self.send_error(404)
            with remote.lock:
                if not (action == 'start' and remote.key == 'stop'):
                    remote.key = action
            remote.seen = time.monotonic()
            self.reply(b'{}', 'application/json')
    return Handler


def my_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(car.CAR)                            # sends nothing, only picks the network
        return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        s.close()


def addresses():
    """All addresses under which a phone may reach this laptop, best guess first."""
    try:
        found = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        found = []
    names = {'172.20.10.': 'iPhone cable', '192.168.42.': 'Android cable', '192.168.137.': 'laptop hotspot',
             '172.16.11.': 'car Wi-Fi'}
    rows = []
    for address in dict.fromkeys(found + [my_address()]):
        if not address.startswith(('127.', '169.254.')):
            name = next((n for start, n in names.items() if address.startswith(start)), 'other network')
            rows.append((name, address))
    order = list(names.values())
    order.insert(3, 'other network')
    return sorted(rows, key=lambda row: order.index(row[0]))


def show_code(name, link):
    """Open a picture with a QR code: point the phone's camera at it."""
    code = cv.QRCodeEncoder.create().encode(link)
    side = code.shape[0] * (600 // code.shape[0])
    code = cv.resize(code, (side, side), interpolation=cv.INTER_NEAREST)
    page = np.full((side + 190, side + 120), 255, np.uint8)
    page[40:40 + side, 60:60 + side] = code
    for i, text in enumerate((f'Phone on: {name}', 'Scan with the phone camera', link)):
        cv.putText(page, text, (60, side + 85 + 35 * i), cv.FONT_HERSHEY_SIMPLEX, .75, 0, 2, cv.LINE_AA)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'phone_qr.png')
    try:
        if cv.imwrite(path, page) and hasattr(os, 'startfile'):
            os.startfile(path)                        # Windows opens it like a photo
    except OSError as error:
        print('Could not open the QR code:', error)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--seconds', type=int, default=60)
    p.add_argument('--pace', type=float, help='wanted speed, 0.3 to 4; default 2.4')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--here', action='store_true', help='open the page in the browser of this laptop')
    a = p.parse_args()
    if not 1 <= a.seconds <= 90:
        raise SystemExit('--seconds must be 1..90')
    cfg = car.load_config()
    if a.pace:
        cfg['pace'] = max(.3, min(4.0, a.pace))
    remote, token = Remote(), secrets.token_urlsafe(6)
    remote.install()
    server = ThreadingHTTPServer(('0.0.0.0', a.port), handler(remote, token))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rows = addresses()
    print('\nOpen on the phone:' if rows else '\nNo network yet. Connect the phone and start again.')
    for name, address in rows:
        print(f'  {name + ":":16s} http://{address}:{a.port}/?k={token}')
    print()
    if a.here:
        webbrowser.open(f'http://127.0.0.1:{a.port}/?k={token}')
    elif rows:
        show_code(rows[0][0], f'http://{rows[0][1]}:{a.port}/?k={token}')
    try:
        while not remote.quit:                        # one round = preview + one run
            car.live(cfg, True, a.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        remote.quit = True
        server.shutdown()


if __name__ == '__main__':
    main()
