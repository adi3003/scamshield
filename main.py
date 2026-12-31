"""ScamShield: checks an SMS or WhatsApp message for the scams that are common in India."""

import argparse
import threading
import webbrowser

import uvicorn

from scamshield import bot
from scamshield.api import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", action="store_true", help="start the Telegram bot instead of the page")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only inside a container")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.bot:
        return bot.main()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Open {url}  (press Ctrl+C to stop)")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
