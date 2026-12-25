# The Flet app for Windows, macOS and Linux.
#
# `main(page)` is the Flet entry point (src/main.py runs it). controller.py holds the logic without any interface code; theme.py, widgets.py and
# views/ are the look and the screens. See the README ("The app").


def main(page):
    from maestro.app.app import main as run          # (imported when the app starts, so the logic and widgets can be used and tested on their own)
    return run(page)
