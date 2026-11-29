"""Maximize the launched RViz window without hiding its image docks."""
import os
import sys
import time


def main():
    os.environ['GDK_BACKEND'] = 'x11'
    import gi
    gi.require_version('Wnck', '3.0')
    gi.require_version('Gtk', '3.0')
    from gi.repository import GLib, Gtk, Wnck
    if not Gtk.init_check()[0]:
        return

    pid = int(sys.argv[1])
    screen = Wnck.Screen.get_default()
    if screen is None:
        return
    context = GLib.MainContext.default()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and os.path.exists(f'/proc/{pid}'):
        while context.pending():
            context.iteration(False)
        screen.force_update()
        for window in screen.get_windows():
            if window.get_pid() == pid and window.get_window_type() == Wnck.WindowType.NORMAL:
                window.maximize()
                return
        time.sleep(.15)
