"""Launcher for Hugging Face Spaces (Gradio SDK -> Streamlit on port 7860)."""
import os
import sys


def main():
    port = os.environ.get("PORT", "7860")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        f"--server.port={port}",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
    ]
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
