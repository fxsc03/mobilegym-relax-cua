#!/usr/bin/env python3
"""Serve the shared MobileGym release archive without extracting its tiny files."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
import re
import tarfile
from urllib.parse import unquote, urlsplit


class AssetServer(ThreadingHTTPServer):
    # A phone loads many theme icons concurrently; several GRPO branches can
    # exceed HTTPServer's default backlog of five before accept() catches up.
    request_queue_size = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--port', type=int, default=4182)
    args = parser.parse_args()
    files = {}
    with tarfile.open(args.archive, 'r|gz') as archive:
        for member in archive:
            if member.isfile():
                name = member.name.removeprefix('./').removeprefix('mobilegym-data/')
                files[name] = archive.extractfile(member).read()
    if 'themes/manifest.json' not in files:
        raise RuntimeError('Archive is missing themes/manifest.json')
    print(f'Ready: {len(files)} assets, {sum(map(len, files.values())) / 2**30:.2f} GiB in memory', flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_HEAD(self):
            self.serve(False)

        def do_GET(self):
            self.serve(True)

        def serve(self, body):
            name = unquote(urlsplit(self.path).path).lstrip('/')
            data = files.get(name)
            if data is None:
                self.send_error(404)
                return
            start, end = 0, len(data) - 1
            partial = False
            range_header = self.headers.get('Range')
            if range_header:
                match = re.fullmatch(r'bytes=(\d*)-(\d*)', range_header)
                if not match or not any(match.groups()):
                    self.send_error(416)
                    return
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    start = max(0, len(data) - int(last))
                if start > end or start >= len(data):
                    self.send_error(416)
                    return
                partial = True
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'public, max-age=2592000')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
            self.end_headers()
            if body:
                try:
                    self.wfile.write(memoryview(data)[start:end + 1])
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def log_message(self, *_):
            pass

    AssetServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
