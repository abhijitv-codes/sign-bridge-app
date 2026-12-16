"""
Standalone Native Desktop App Launcher for Sign Bridge App.
Launches the Flask AI backend in a background thread and opens
a high-performance, native desktop application window using PyWebView.
"""

import sys
import time
import threading
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from werkzeug.serving import make_server

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from app import app

def wait_for_server(url, server_thread, timeout=15):
    """Waits until Flask responds, or reports that startup failed."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not server_thread.is_alive():
            raise RuntimeError("The Flask server stopped before it became ready.")
        try:
            with urlopen(url, timeout=0.5) as response:
                if response.status < 500:
                    return
        except (URLError, TimeoutError, OSError):
            time.sleep(0.1)
    raise TimeoutError(f"The Flask server did not become ready within {timeout} seconds.")

def main():
    print("=" * 65)
    print("  Sign Bridge App - Desktop Application Launcher")
    print("  Hand Gesture & Sign Language to Speech Translator")
    print("=" * 65)
    # Let the OS choose an available local port so a separate web-app instance
    # cannot prevent the desktop app from starting.
    server = make_server(config.FLASK_HOST, 0, app, threaded=True)
    target_url = f"http://{config.FLASK_HOST}:{server.server_port}"
    print(f"[*] Starting backend Flask server on {target_url} ...")

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    translator_url = f"{target_url}/translator"

    try:
        wait_for_server(f"{target_url}/", server_thread)
    except Exception as e:
        print(f"[!] Flask server could not start: {e}")
        if server_thread.is_alive():
            server.shutdown()
            server_thread.join(timeout=3)
        server.server_close()
        return

    try:
        import webview
        print("[*] Launching native PyWebView desktop GUI window...")
        webview.create_window(
            title="Sign Bridge App - Hand Gesture & Sign Language Translator",
            url=translator_url,
            width=1320,
            height=880,
            min_size=(1024, 720),
            confirm_close=False,
            text_select=True
        )
        webview.start()
        print("[*] Native desktop window closed by user. Exiting.")
    except Exception as e:
        print(f"[!] PyWebView window could not open ({e}).")
        print(f"[*] Opening application in default browser: {translator_url}")
        webbrowser.open(translator_url)
        print("[*] App is running! Press Ctrl+C in this terminal to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[*] Shutting down desktop app. Goodbye!")
    finally:
        if server_thread.is_alive():
            server.shutdown()
            server_thread.join(timeout=3)
        server.server_close()

if __name__ == "__main__":
    main()
