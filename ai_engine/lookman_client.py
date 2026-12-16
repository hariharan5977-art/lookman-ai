"""
lookman_client.py — Python client for the Lookman AI model engine.

The engine runs as a Rust service (`lookman-ai ai:serve`, default port 8099).
This module talks to it over HTTP using only the Python standard library.

Quick start
-----------
    from lookman_client import LookmanClient

    client = LookmanClient()                       # default: http://127.0.0.1:8099

    # One-shot answer
    answer = client.ask("How much storage do 16 cameras need for 30 days at 4MP?")
    print(answer)

    # Streamed answer (token by token)
    for chunk in client.stream("Explain DORI in one paragraph"):
        print(chunk, end="", flush=True)
    print()

    # Chat conversation (remembers history)
    chat = client.chat()
    print(chat.send("What is RAID 5?"))
    print(chat.send("And RAID 6?"))    # remembers the previous message

    # With an image
    answer = client.ask("What is in this image?", image_path="snapshot.jpg")

    # Async API (requires Python 3.7+)
    import asyncio
    async def run():
        async with LookmanClient() as c:
            answer = await c.ask_async("List the Lookman PTZ models")
            print(answer)
    asyncio.run(run())
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Generator, Iterator, List, Optional

__all__ = ["LookmanClient", "ChatSession", "LookmanError"]

_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}


class LookmanError(Exception):
    """Raised when the model engine returns an error."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


def _load_image(path: str | Path) -> str:
    """Return a data URL for the image at *path*."""
    p = Path(path)
    mime = _MIME.get(p.suffix.lower(), "image/jpeg")
    data = p.read_bytes()
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _default_base_url() -> str:
    port = os.environ.get("LOOKMAN_AI_PY_PORT", "8099")
    host = os.environ.get("LOOKMAN_AI_PY_HOST", "127.0.0.1")
    return f"http://{host}:{port}"


def _default_api_key() -> Optional[str]:
    v = os.environ.get("LOOKMAN_AI_API_KEY", "").strip()
    return v or None


class LookmanClient:
    """
    HTTP client for the Lookman AI model engine.

    Parameters
    ----------
    base_url : str, optional
        URL of the model API (default: ``http://127.0.0.1:8099``).
        Read from LOOKMAN_AI_PY_HOST / LOOKMAN_AI_PY_PORT when not given.
    api_key : str, optional
        Bearer token when ``LOOKMAN_AI_API_KEY`` is set on the server.
        Read from the environment when not given.
    timeout : float
        Seconds to wait for each HTTP response (default: 300).
    max_history : int
        How many past messages to send in a ChatSession (default: 12).
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 300.0,
        max_history: int = 12,
    ) -> None:
        self.base_url = (base_url or _default_base_url()).rstrip("/")
        self.api_key = api_key if api_key is not None else _default_api_key()
        self.timeout = timeout
        self.max_history = max_history

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self, extra: Optional[dict] = None) -> dict:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def _post(self, path: str, body: dict) -> dict:
        """POST *body* to *path*, return parsed JSON, raise LookmanError on failure."""
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail") or exc.reason
            except Exception:
                detail = exc.reason
            raise LookmanError(str(detail), exc.code) from exc
        except urllib.error.URLError as exc:
            raise LookmanError(f"Cannot reach the model engine at {url}: {exc.reason}") from exc

    def _stream(self, path: str, body: dict) -> Iterator[str]:
        """POST *body* to *path*, yield text chunks from an SSE stream."""
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode()
        hdrs = self._headers({"Accept": "text/event-stream"})
        req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        return
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    # OpenAI-style: {"choices":[{"delta":{"content":"..."}}]}
                    chunk = (
                        event.get("choices", [{}])[0]
                        .get("delta", {})
                        .get("content", "")
                    )
                    # /api/chat/stream style: {"chunk":"...","done":...}
                    if not chunk:
                        chunk = event.get("chunk", "")
                    if event.get("error"):
                        raise LookmanError(str(event["error"]))
                    if chunk:
                        yield chunk
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail") or exc.reason
            except Exception:
                detail = exc.reason
            raise LookmanError(str(detail), exc.code) from exc
        except urllib.error.URLError as exc:
            raise LookmanError(f"Cannot reach the model engine at {url}: {exc.reason}") from exc

    def _build_messages(
        self, messages: List[dict], image_path: Optional[str | Path] = None
    ) -> tuple[List[dict], Optional[str]]:
        """Trim to max_history and resolve the image."""
        trimmed = messages[-self.max_history :] if len(messages) > self.max_history else messages
        image_b64 = _load_image(image_path) if image_path else None
        return trimmed, image_b64

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def health(self) -> dict:
        """Return the engine's /health JSON (status, model, device …)."""
        url = f"{self.base_url}/health"
        hdrs = self._headers()
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise LookmanError(exc.reason, exc.code) from exc
        except urllib.error.URLError as exc:
            raise LookmanError(f"Cannot reach {url}: {exc.reason}") from exc

    def is_online(self) -> bool:
        """Return True when the engine is reachable and reports ONLINE."""
        try:
            return self.health().get("status") == "ONLINE"
        except LookmanError:
            return False

    def ask(
        self,
        question: str,
        image_path: Optional[str | Path] = None,
        *,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> str:
        """
        Send a single question, return the full answer as a string.

        Parameters
        ----------
        question : str
            The question or instruction.
        image_path : str or Path, optional
            Path to a JPEG/PNG/WEBP image to attach.
        temperature : float
            Sampling temperature (0 = greedy, 0.3 = default).
        max_tokens : int
            Maximum tokens in the reply.
        """
        messages = [{"role": "user", "content": question}]
        trimmed, image = self._build_messages(messages, image_path)
        body: dict = {
            "messages": trimmed,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if image:
            body["imageBase64"] = image
        result = self._post("/v1/chat/completions", body)
        try:
            return result["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError) as exc:
            raise LookmanError(f"Unexpected response format: {result}") from exc

    def stream(
        self,
        question: str,
        image_path: Optional[str | Path] = None,
        *,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> Generator[str, None, None]:
        """
        Send a question and yield text chunks as the model generates them.

        Usage::

            for chunk in client.stream("Explain DORI"):
                print(chunk, end="", flush=True)
            print()
        """
        messages = [{"role": "user", "content": question}]
        trimmed, image = self._build_messages(messages, image_path)
        body: dict = {
            "messages": trimmed,
            "stream": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if image:
            body["imageBase64"] = image
        yield from self._stream("/v1/chat/completions", body)

    def chat(self) -> "ChatSession":
        """
        Return a new ChatSession that keeps conversation history.

        Usage::

            session = client.chat()
            print(session.send("What is RAID 6?"))
            print(session.send("Compare it with RAID 5"))
        """
        return ChatSession(self)

    # ------------------------------------------------------------------
    # Async context manager (uses asyncio + urllib in a thread pool)
    # ------------------------------------------------------------------

    async def ask_async(
        self,
        question: str,
        image_path: Optional[str | Path] = None,
        *,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> str:
        """Async version of ask(); runs the blocking call in a thread."""
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.ask(question, image_path, temperature=temperature, max_tokens=max_tokens),
        )

    async def __aenter__(self) -> "LookmanClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        pass  # nothing to close (urllib opens/closes each connection)


class ChatSession:
    """
    A stateful conversation with the model: keeps history across .send() calls.

    Do not create directly; use ``LookmanClient.chat()``.
    """

    def __init__(self, client: LookmanClient) -> None:
        self._client = client
        self._history: List[dict] = []

    def send(
        self,
        message: str,
        image_path: Optional[str | Path] = None,
        *,
        temperature: float = 0.3,
        max_tokens: int = 512,
        stream: bool = False,
    ) -> str:
        """
        Send *message*, optionally with an image, return the reply as a string.

        When *stream* is True the tokens are printed to stdout as they arrive
        and the full text is still returned.
        """
        self._history.append({"role": "user", "content": message})
        trimmed, image = self._client._build_messages(self._history, image_path)
        body: dict = {
            "messages": trimmed,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if image:
            body["imageBase64"] = image

        if stream:
            body["stream"] = True
            reply_parts: List[str] = []
            for chunk in self._client._stream("/v1/chat/completions", body):
                print(chunk, end="", flush=True)
                reply_parts.append(chunk)
            print()
            reply = "".join(reply_parts).strip()
        else:
            result = self._client._post("/v1/chat/completions", body)
            try:
                reply = result["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError) as exc:
                self._history.pop()  # remove the failed user message
                raise LookmanError(f"Unexpected response format: {result}") from exc

        self._history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self) -> None:
        """Clear the conversation history."""
        self._history.clear()

    @property
    def history(self) -> List[dict]:
        """Read-only view of the conversation so far."""
        return list(self._history)


# ---------------------------------------------------------------------------
# CLI shim: `python lookman_client.py "your question here"`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if not args:
        print("Usage: python lookman_client.py \"Your question\"  [image_path]")
        print("       python lookman_client.py --health")
        sys.exit(1)

    client = LookmanClient()

    if args[0] == "--health":
        try:
            info = client.health()
            print(json.dumps(info, indent=2))
        except LookmanError as err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
    else:
        question = args[0]
        image = args[1] if len(args) > 1 else None
        try:
            for chunk in client.stream(question, image):
                print(chunk, end="", flush=True)
            print()
        except LookmanError as err:
            print(f"Error: {err}", file=sys.stderr)
            sys.exit(1)
