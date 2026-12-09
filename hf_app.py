"""Launcher for Hugging Face Spaces (ZeroGPU Free):
Starts Gradio (for ZeroGPU @spaces.GPU lifecycle) on 7861,
Streamlit on 8501, and proxies HTTP + WebSockets on port 7860.
"""
import asyncio
import os
import subprocess
import sys

import gradio as gr
import httpx
import spaces
import uvicorn
import websockets
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect


@spaces.GPU
def _gpu_warmup():
    return True


def _start_gradio_for_zerogpu():
    with gr.Blocks() as demo:
        btn = gr.Button("GPU Ready")
        out = gr.Textbox()
        btn.click(_gpu_warmup, outputs=out)
    demo.launch(server_name="127.0.0.1", server_port=7861, prevent_thread_lock=True, quiet=True)


def _start_streamlit():
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port=8501",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
    ]
    return subprocess.Popen(cmd)


app = FastAPI()
_http_client = httpx.AsyncClient(base_url="http://127.0.0.1:8501", timeout=None)


@app.websocket("/{path:path}")
async def ws_proxy(websocket: WebSocket, path: str):
    subprotocols = websocket.scope.get("subprotocols", [])
    await websocket.accept(subprotocol=subprotocols[0] if subprotocols else None)
    qs = websocket.url.query
    target = f"ws://127.0.0.1:8501/{path}" + (f"?{qs}" if qs else "")
    try:
        async with websockets.connect(target, subprotocols=subprotocols or None, max_size=None) as upstream:
            async def c2s():
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg["type"] == "websocket.disconnect":
                            break
                        if "bytes" in msg and msg["bytes"] is not None:
                            await upstream.send(msg["bytes"])
                        elif "text" in msg and msg["text"] is not None:
                            await upstream.send(msg["text"])
                except WebSocketDisconnect:
                    pass

            async def s2c():
                try:
                    async for data in upstream:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(data)
                except Exception:
                    pass

            await asyncio.gather(c2s(), s2c())
    except Exception:
        await websocket.close()


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def http_proxy(request: Request, path: str):
    url = f"/{path}" + (f"?{request.url.query}" if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    body = await request.body()
    resp = await _http_client.request(request.method, url, headers=headers, content=body)
    excluded = {"content-encoding", "content-length", "transfer-encoding", "connection"}
    out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in excluded}
    return Response(content=resp.content, status_code=resp.status_code, headers=out_headers)


if __name__ == "__main__":
    _start_streamlit()
    _start_gradio_for_zerogpu()
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
