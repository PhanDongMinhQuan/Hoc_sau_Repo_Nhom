"""Dùng cùng các mô-đun như khi gọi python scripts/<tệp>.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
