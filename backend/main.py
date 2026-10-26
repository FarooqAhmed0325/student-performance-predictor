"""Entry-point shim so the classic command also works from the backend/ folder:

    uvicorn main:app --host 0.0.0.0 --port 10000

The application itself lives in app/main.py (`uvicorn app.main:app` is equivalent).
"""

from app.main import app

__all__ = ["app"]
