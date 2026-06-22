#!/usr/bin/env python3
import base64
import hashlib
import json
import mimetypes
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ========== WebSocket Protocol (RFC 6455) ==========
WS_MAGIC = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def compute_accept_key(client_key: str) -> str:
    sha1 = hashlib.sha1(client_key.encode("utf-8") + WS_MAGIC)
    return base64.b64encode(sha1.digest()).decode("utf-8")


def encode_frame(opcode: int, payload: bytes) -> bytes:
    fin = 0x80
    length = len(payload)

    if length < 126:
        header = bytes([fin | opcode, length])
    elif length < 65536:
        header = bytes([fin | opcode, 126]) + length.to_bytes(2, "big")
    else:
        header = bytes([fin | opcode, 127]) + length.to_bytes(8, "big")

    return header + payload


def decode_frame(sock):
    header = sock.recv(2)
    if len(header) < 2:
        return None

    opcode = header[0] & 0x0F
    masked = (header[1] & 0x80) != 0
    payload_len = header[1] & 0x7F

    if not masked:
        raise Exception("Client frames must be masked")

    if payload_len == 126:
        ext_len = sock.recv(2)
        if len(ext_len) < 2:
            return None
        payload_len = int.from_bytes(ext_len, "big")
    elif payload_len == 127:
        ext_len = sock.recv(8)
        if len(ext_len) < 8:
            return None
        payload_len = int.from_bytes(ext_len, "big")

    mask = sock.recv(4)
    if len(mask) < 4:
        return None

    payload = bytearray(payload_len)
    view = memoryview(payload)
    bytes_read = 0
    while bytes_read < payload_len:
        chunk = sock.recv(payload_len - bytes_read)
        if not chunk:
            return None
        view[bytes_read : bytes_read + len(chunk)] = chunk
        bytes_read += len(chunk)

    # Unmask
    for i in range(payload_len):
        payload[i] ^= mask[i % 4]

    return opcode, bytes(payload)


# ========== Configuration ==========
PORT = int(os.environ.get("BRAINSTORM_PORT", 0))
HOST = os.environ.get("BRAINSTORM_HOST", "127.0.0.1")
URL_HOST = os.environ.get("BRAINSTORM_URL_HOST", "localhost" if HOST == "127.0.0.1" else HOST)
SESSION_DIR = Path(os.environ.get("BRAINSTORM_DIR", "/tmp/brainstorm"))
CONTENT_DIR = SESSION_DIR / "content"
STATE_DIR = SESSION_DIR / "state"

try:
    TOKEN_FILE = os.environ.get("BRAINSTORM_TOKEN_FILE")
    if TOKEN_FILE and Path(TOKEN_FILE).exists():
        TOKEN = Path(TOKEN_FILE).read_text().strip()
    else:
        TOKEN = uuid.uuid4().hex
except Exception:
    TOKEN = uuid.uuid4().hex

COOKIE_NAME = "brainstorm-key"

HELPER_JS = """
(function() {
  const MIN_RECONNECT_MS = 500;
  const MAX_RECONNECT_MS = 30000;
  const TOMBSTONE_AFTER_MS = 15000;

  if (typeof window === 'undefined') return;

  let ws = null;
  let eventQueue = [];
  let reconnectDelay = MIN_RECONNECT_MS;
  let reconnectTimer = null;
  let disconnectedSince = null;
  let everConnected = false;
  let tombstoneShown = false;

  function sessionKey() {
    try { return window.sessionStorage && window.sessionStorage.getItem('brainstorm-session-key'); } catch (e) {}
    return null;
  }

  function websocketUrl() {
    const key = sessionKey();
    return 'ws://' + window.location.host + (key ? '/?key=' + encodeURIComponent(key) : '');
  }

  function reloadAfterRecovery() {
    const key = sessionKey();
    if (key) window.location.replace('/?key=' + encodeURIComponent(key));
    else window.location.reload();
  }

  function setStatus(state) {
    const el = document.querySelector('.status');
    if (!el) return;
    const map = {
      connecting:   ['Connecting…',   'var(--text-tertiary)'],
      connected:    ['Connected',     'var(--success)'],
      reconnecting: ['Reconnecting…', 'var(--warning)'],
      disconnected: ['Disconnected',  'var(--error)']
    };
    const [text, color] = map[state] || map.disconnected;
    el.textContent = text;
    el.style.setProperty('--status-color', color);
  }

  function showTombstone() {
    if (tombstoneShown) return;
    tombstoneShown = true;
    const el = document.createElement('div');
    el.id = 'bs-tombstone';
    el.style.cssText = 'position:fixed;inset:0;z-index:99999;display:flex;' +
      'align-items:center;justify-content:center;padding:2rem;text-align:center;' +
      'background:rgba(20,20,22,0.92);color:#f5f5f7;font-family:system-ui,sans-serif';
    el.innerHTML = '<div style="max-width:480px">' +
      '<h2 style="margin:0 0 .5rem;font-weight:600">Companion paused</h2>' +
      '<p style="margin:0;opacity:.85">This brainstorm companion has stopped. ' +
      'Ask your coding agent to bring it back — this page reconnects automatically.</p></div>';
    if (document.body) document.body.appendChild(el);
  }

  function connect() {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    setStatus(everConnected ? 'reconnecting' : 'connecting');
    ws = new WebSocket(websocketUrl());

    ws.onopen = () => {
      const recovered = tombstoneShown;
      everConnected = true;
      disconnectedSince = null;
      reconnectDelay = MIN_RECONNECT_MS;
      tombstoneShown = false;
      setStatus('connected');
      eventQueue.forEach(e => ws.send(JSON.stringify(e)));
      eventQueue = [];
      if (recovered) reloadAfterRecovery();
    };

    ws.onmessage = (msg) => {
      let data;
      try { data = JSON.parse(msg.data); } catch (e) { return; }
      if (data.type === 'reload') window.location.reload();
    };

    ws.onclose = () => {
      ws = null;
      if (disconnectedSince === null) disconnectedSince = Date.now();
      if (Date.now() - disconnectedSince >= TOMBSTONE_AFTER_MS) {
        setStatus('disconnected');
        showTombstone();
      } else setStatus('reconnecting');
      
      reconnectTimer = setTimeout(connect, reconnectDelay);
      reconnectDelay = Math.min(reconnectDelay * 2, MAX_RECONNECT_MS);
    };

    ws.onerror = () => { try { ws.close(); } catch (e) {} };
  }

  function sendEvent(event) {
    event.timestamp = Date.now();
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(event));
    else eventQueue.push(event);
  }

  document.addEventListener('click', (e) => {
    const target = e.target.closest('[data-choice]');
    if (!target) return;
    sendEvent({
      type: 'click',
      text: target.textContent.trim(),
      choice: target.dataset.choice,
      id: target.id || null
    });
  });

  window.selectedChoice = null;
  window.toggleSelect = function(el) {
    const container = el.closest('.options') || el.closest('.cards');
    const multi = container && container.dataset.multiselect !== undefined;
    if (container && !multi) {
      container.querySelectorAll('.option, .card').forEach(o => o.classList.remove('selected'));
    }
    if (multi) el.classList.toggle('selected');
    else el.classList.add('selected');
    window.selectedChoice = el.dataset.choice;
  };

  window.brainstorm = {
    send: sendEvent,
    choice: (value, metadata = {}) => sendEvent({ type: 'choice', value, ...metadata })
  };

  connect();
})();
"""

clients = set()
clients_lock = threading.Lock()
last_activity = time.time()


def touch_activity():
    global last_activity
    last_activity = time.time()


def broadcast(msg: dict):
    frame = encode_frame(1, json.dumps(msg).encode("utf-8"))
    with clients_lock:
        dead = set()
        for sock in clients:
            try:
                sock.sendall(frame)
            except Exception:
                dead.add(sock)
        for sock in dead:
            clients.remove(sock)


# ========== HTTP Handler ==========
class BrainstormHandler(BaseHTTPRequestHandler):
    def check_auth(self):
        # Check query param
        query = parse_qs(urlparse(self.path).query)
        if "key" in query and query["key"][0] == TOKEN:
            return True

        # Check cookie
        cookie_header = self.headers.get("Cookie", "")
        cookies = dict(item.split("=", 1) for item in cookie_header.split("; ") if "=" in item)
        if cookies.get(COOKIE_NAME) == TOKEN:
            return True

        return False

    def do_GET(self):
        if not self.check_auth():
            self.send_response(403)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"Forbidden. Invalid or missing ?key=")
            return

        touch_activity()

        # Upgrade to WebSocket?
        if self.headers.get("Upgrade", "").lower() == "websocket":
            self.handle_websocket()
            return

        parsed_path = urlparse(self.path).path

        self.send_response(200)
        self.send_header("Set-Cookie", f"{COOKIE_NAME}={TOKEN}; HttpOnly; SameSite=Strict; Path=/")

        if parsed_path == "/":
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            # Serve the newest html file from content dir
            html_files = sorted(
                CONTENT_DIR.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            if html_files:
                content = html_files[0].read_text()
            else:
                content = "<html><body><h1>Waiting for screens...</h1></body></html>"

            # Inject helper script
            script = f"<script>{HELPER_JS}</script>"
            if "</body>" in content:
                content = content.replace("</body>", f"{script}</body>")
            else:
                content += script

            self.wfile.write(content.encode("utf-8"))

        elif parsed_path.startswith("/files/"):
            filename = parsed_path.split("/")[-1]
            filepath = CONTENT_DIR / filename
            if not filepath.exists() or not filepath.is_file():
                self.send_response(404)
                self.end_headers()
                return

            mime, _ = mimetypes.guess_type(str(filepath))
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.end_headers()
            self.wfile.write(filepath.read_bytes())
        else:
            self.send_response(404)
            self.end_headers()

    def handle_websocket(self):
        client_key = self.headers.get("Sec-WebSocket-Key")
        if not client_key:
            self.send_error(400)
            return

        accept_key = compute_accept_key(client_key)

        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key)
        self.end_headers()

        sock = self.connection
        with clients_lock:
            clients.add(sock)

        try:
            while True:
                res = decode_frame(sock)
                if not res:
                    break
                opcode, payload = res

                if opcode == 1:  # TEXT
                    touch_activity()
                    try:
                        data = json.loads(payload.decode("utf-8"))
                        print(json.dumps({"source": "user-event", **data}), flush=True)
                        if data.get("choice"):
                            with open(STATE_DIR / "events", "a") as f:
                                f.write(json.dumps(data) + "\n")
                    except Exception as e:
                        print(f"WS error: {e}", file=sys.stderr)
                elif opcode == 8:  # CLOSE
                    break
        except Exception:
            pass
        finally:
            with clients_lock:
                if sock in clients:
                    clients.remove(sock)


class ThreadedHTTPServer(HTTPServer):
    def process_request(self, request, client_address):
        t = threading.Thread(target=self.__new_request, args=(request, client_address))
        t.daemon = True
        t.start()

    def __new_request(self, request, client_address):
        self.finish_request(request, client_address)
        self.shutdown_request(request)


def watch_directory():
    known_files = set(f.name for f in CONTENT_DIR.glob("*.html"))
    while True:
        time.sleep(0.5)
        current_files = set(f.name for f in CONTENT_DIR.glob("*.html"))
        new_files = current_files - known_files

        if new_files:
            known_files.update(new_files)
            for new_file in new_files:
                events_file = STATE_DIR / "events"
                if events_file.exists():
                    events_file.unlink()
                print(
                    json.dumps({"type": "screen-added", "file": str(CONTENT_DIR / new_file)}),
                    flush=True,
                )
            broadcast({"type": "reload"})


def main():
    CONTENT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    server = ThreadedHTTPServer((HOST, PORT), BrainstormHandler)
    bound_port = server.server_port

    port_file = os.environ.get("BRAINSTORM_PORT_FILE")
    if port_file:
        Path(port_file).write_text(str(bound_port))
    if TOKEN_FILE:
        Path(TOKEN_FILE).write_text(TOKEN)

    info = {
        "type": "server-started",
        "port": bound_port,
        "host": HOST,
        "url_host": URL_HOST,
        "url": f"http://{URL_HOST}:{bound_port}/?key={TOKEN}",
        "screen_dir": str(CONTENT_DIR),
        "state_dir": str(STATE_DIR),
    }
    print(json.dumps(info), flush=True)
    (STATE_DIR / "server-info").write_text(json.dumps(info) + "\n")

    # Start directory watcher
    t = threading.Thread(target=watch_directory, daemon=True)
    t.start()

    # Start lifecycle checker
    timeout_ms = int(os.environ.get("BRAINSTORM_IDLE_TIMEOUT_MS", 4 * 60 * 60 * 1000))

    def check_lifecycle():
        while True:
            time.sleep(60)
            if (time.time() - last_activity) * 1000 > timeout_ms:
                print(json.dumps({"type": "server-stopped", "reason": "idle timeout"}), flush=True)
                os._exit(0)

    t2 = threading.Thread(target=check_lifecycle, daemon=True)
    t2.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
