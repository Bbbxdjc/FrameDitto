from .portrait import LIP_ROWS, write_landmarks


class Preview:
    def __init__(self, image):
        import tkinter as tk
        from PIL import ImageTk

        self.root = tk.Tk()
        self.root.title("FrameDitto C0")
        self.closed = False
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _event: self.close())
        self.tk_image = ImageTk.PhotoImage
        self.label = tk.Label(self.root)
        self.label.pack()
        self.show(image)

    def show(self, image):
        if self.closed:
            return
        display = image.copy()
        display.thumbnail((900, 720))
        self.photo = self.tk_image(display)
        self.label.configure(image=self.photo)
        self.root.update()

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.destroy()


def annotate(image, destination, max_open):
    import tkinter as tk
    from PIL import ImageTk

    from .portrait import Portrait

    points = []
    names = ["left corner", "right corner"] + [
        f"{row.replace('_', ' ')}, point {index} of 3 (left to right)"
        for row in LIP_ROWS for index in (1, 2, 3)
    ]
    display = image.copy()
    display.thumbnail((900, 690))
    scale_x = image.width / display.width
    scale_y = image.height / display.height
    root = tk.Tk()
    root.title("Mark FrameDitto C0 mouth landmarks")
    instruction = tk.StringVar()
    tk.Label(root, textvariable=instruction, wraplength=850).pack()
    canvas = tk.Canvas(root, width=display.width, height=display.height, highlightthickness=0)
    canvas.pack()
    photo = ImageTk.PhotoImage(display)
    canvas.create_image(0, 0, image=photo, anchor="nw")

    def refresh():
        canvas.delete("point")
        for x, y in points:
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#ffdc64", tags="point")
        label = names[len(points)] if len(points) < len(names) else "Press Enter to save"
        instruction.set(f"{len(points)}/{len(names)}. {label}. Backspace undoes a point.")

    def click(event):
        if len(points) < len(names):
            points.append((event.x, event.y))
            refresh()

    def undo(_event):
        if points:
            points.pop()
            refresh()

    def save(_event):
        if len(points) != len(names):
            return
        coords = [(round(x * scale_x, 3), round(y * scale_y, 3)) for x, y in points]
        rows = {row: coords[2 + i * 3:5 + i * 3] for i, row in enumerate(LIP_ROWS)}
        try:
            Portrait(image, {"size": list(image.size), "corners": coords[:2], **rows}, max_open)
            write_landmarks(destination, image.size, coords[:2], rows)
        except (ValueError, OSError) as error:
            instruction.set(f"{error} Backspace undoes a point.")
            return
        root.destroy()

    canvas.bind("<Button-1>", click)
    root.bind("<BackSpace>", undo)
    root.bind("<Return>", save)
    refresh()
    root.mainloop()
