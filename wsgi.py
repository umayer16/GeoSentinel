"""
wsgi.py — Production entry point for Gunicorn.
Render and Railway both look for `server` in this file.

Gunicorn command:
    gunicorn wsgi:server --workers 1 --threads 2 --timeout 120
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import app

# Expose the Flask server that Dash wraps
server = app.server
