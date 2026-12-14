# Run this once to authorize YouTube access.
# It opens a browser, you sign in, and the token is saved automatically.
#
# Usage:
#   (from the project root)
#   python save_token.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.upload.youtube import _do_oauth, _SCOPES
from config.loader import load_settings, get

load_settings()

secrets_path = Path(get("youtube.client_secrets", "client_secrets.json"))
token_path   = Path(get("youtube.token_file",   "youtube_token.json"))

creds = _do_oauth(secrets_path)
token_path.write_text(creds.to_json(), encoding="utf-8")
print(f"Token saved to: {token_path}")
