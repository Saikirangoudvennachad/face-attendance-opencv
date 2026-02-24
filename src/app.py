import tkinter as tk

from db import init_db
from ui import AttendanceUI


def main():
    init_db()
    root = tk.Tk()
    AttendanceUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()