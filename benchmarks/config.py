"""Machine-specific settings. Set these as environment variables (see .env.example)."""
import os

PI_HOST = os.environ.get("PI_HOST", "pi@raspberrypi.local")   # SSH user@host of the Raspberry Pi
PI_IP = PI_HOST.split("@")[-1]
PI_PASS = os.environ.get("PI_PASS", "")                       # SSH password; never commit it
PI_REPO_DIR = os.environ.get("PI_REPO_DIR", "~/Perfomance-Analysis-Federated-Learning")
PI_PYTHON = os.environ.get("PI_PYTHON", "~/.pyenv/versions/3.9.16/bin/python3")
