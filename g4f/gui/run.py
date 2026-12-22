from .gui_parser import gui_parser as gui_parser
from ..cookies import read_cookie_files
from ..gui import run_gui
from ..Provider import ProviderLoader

import argparse

import g4f.cookies
import g4f.debug


def run_gui_args(args: argparse.Namespace) -> None:
    if args.debug:
        g4f.debug.logging = True
    if not args.ignore_cookie_files:
        read_cookie_files()
    host = args.host
    port = args.port
    debug = args.debug
    if args.cookie_browsers:
        g4f.cookies.BROWSERS = [
            browser for browser in g4f.cookies.BROWSERS
            if browser.__name__ in args.cookie_browsers
        ]
    if args.ignored_providers:
        ProviderLoader.ignored = args.ignored_providers

    run_gui(host, port, debug)


if __name__ == "__main__":
    parser = gui_parser()
    args = parser.parse_args()
    run_gui_args(args)
