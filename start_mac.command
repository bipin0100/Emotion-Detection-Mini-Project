#!/bin/bash
# Double-click this file in Finder (or run ./start_mac.command) to set up and start the app on macOS.
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and run this file again."
  read -n 1 -s -r -p "Press any key to close"; exit 1
fi
if [ ! -d venv ]; then
  echo "Creating the virtual environment (first run only) ..."
  python3 -m venv venv
fi
source venv/bin/activate
pip install -q -r requirements.txt
(sleep 3; open "http://127.0.0.1:8000") &
python run.py
