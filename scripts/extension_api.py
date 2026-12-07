"""Local-only JSON API for the DSP browser extension."""
import base64
import binascii
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGED_APP = PROJECT_ROOT / 'DSP-app'
ROOT = PACKAGED_APP if (PACKAGED_APP / 'scripts/app_inference.py').is_file() else PROJECT_ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
import app_inference as inference
Detector = inference.Detector
MODELS = inference.MODELS
MAX_BYTES = inference.MAX_BYTES
validate_input = inference.validate_input


def verify_portable(self, path):
    """Use manifest paths consistently on Windows and POSIX."""
    key = path.relative_to(ROOT).as_posix()
    expected = self.hashes.get(key)
    if expected is None or inference.digest(path) != expected:
        raise RuntimeError('A frozen model file has changed. Restore the evaluated artifact before inference.')


# The app ZIP predates this Windows path-separator correction.
Detector.verify = verify_portable


class Handler(BaseHTTPRequestHandler):
    detector = None

    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        origin = self.headers.get('Origin', '')
        if origin.startswith(('chrome-extension://', 'edge-extension://')):
            self.send_header('Access-Control-Allow-Origin', origin)
            self.send_header('Vary', 'Origin')
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        origin = self.headers.get('Origin', '')
        if not origin.startswith(('chrome-extension://', 'edge-extension://')):
            return self.send_json(403, {'error': 'Browser extension origin required.'})
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', origin)
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Max-Age', '600')
        self.end_headers()

    def do_GET(self):
        if self.path == '/health':
            return self.send_json(200, {'ready': True})
        self.send_json(404, {'error': 'Not found.'})

    def do_POST(self):
        origin = self.headers.get('Origin', '')
        if not origin.startswith(('chrome-extension://', 'edge-extension://')):
            return self.send_json(403, {'error': 'Browser extension origin required.'})
        if self.path != '/predict':
            return self.send_json(404, {'error': 'Not found.'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > (MAX_BYTES * 4 // 3 + 20_000):
                return self.send_json(413, {'error': 'Image is too large; use an image under 10 MB.'})
            request = json.loads(self.rfile.read(size))
            image_bytes = base64.b64decode(request['image'].split(',', 1)[-1], validate=True)
            image, caption = validate_input(image_bytes, request.get('caption', ''))
            self.send_json(200, self.detector.predict(image, caption, MODELS[0]))
        except (KeyError, ValueError, binascii.Error, json.JSONDecodeError) as exc:
            self.send_json(400, {'error': str(exc) or 'Invalid request.'})
        except (RuntimeError, OSError):
            self.send_json(503, {'error': 'Inference is unavailable. Check the local app and model files.'})

    def log_message(self, fmt, *args):
        print('%s - %s' % (self.address_string(), fmt % args))


def main():
    print(f'Loading frozen DSP model from {ROOT}...')
    Handler.detector = Detector()
    print('DSP extension API: http://127.0.0.1:8765')
    ThreadingHTTPServer(('127.0.0.1', 8765), Handler).serve_forever()


if __name__ == '__main__':
    main()

