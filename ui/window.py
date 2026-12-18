# -*- coding: utf-8 -*-
"""
原生轻量桌面壳（GTK3 + WebKit2）：在 AiBox 屏幕上直接全屏渲染 React 前端，
不启动 Firefox，无地址栏/标签页，退出 app.py 时自动关闭。
"""
import os
import signal
import sys

# Jetson Tegra 上禁用硬件合成可避免 WebKit2GTK 黑屏
os.environ.setdefault("WEBKIT_DISABLE_COMPOSITING_MODE", "1")

import gi  # noqa: E402

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.0")
from gi.repository import Gdk, Gtk, WebKit2  # noqa: E402


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
    if "snap=" not in url:
        url += ("&snap=1" if "?" in url else "?snap=1")
    fullscreen = "--windowed" not in sys.argv

    win = Gtk.Window(title="智能仓储物流分拣系统 · Smart Sorting")
    win.set_default_size(1280, 720)
    win.connect("destroy", Gtk.main_quit)

    wv = WebKit2.WebView()
    settings = wv.get_settings()
    settings.set_enable_javascript(True)
    settings.set_enable_developer_extras(False)
    settings.set_javascript_can_access_clipboard(False)
    wv.load_uri(url)
    win.add(wv)

    state = {"fs": fullscreen}

    def on_key(_widget, ev):
        if ev.keyval == Gdk.KEY_F11:
            if state["fs"]:
                win.unfullscreen()
            else:
                win.fullscreen()
            state["fs"] = not state["fs"]
            return True
        if ev.keyval == Gdk.KEY_Escape and state["fs"]:
            win.unfullscreen()
            state["fs"] = False
            return True
        return False

    win.connect("key-press-event", on_key)
    win.show_all()
    if fullscreen:
        win.fullscreen()

    signal.signal(signal.SIGTERM, lambda *_: Gtk.main_quit())
    signal.signal(signal.SIGINT, lambda *_: Gtk.main_quit())
    Gtk.main()


if __name__ == "__main__":
    main()
