#!/usr/bin/env python3
"""Entry point for running the web application."""

from web.app import app

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
