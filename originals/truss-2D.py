#!/usr/bin/env python3
# حل خرپای دوبعدی با روش مفصل و رابط کاربری ساده

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import numpy as np
import math
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- توابع خواندن ورودی ---

def parse_nodes(text):
# خواندن گره‌ها: نام، مختصات
    nodes = {}
    lines = text.strip().splitlines()
    for i, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(',', ' ').split()
        if len(parts) != 3:
            raise ValueError(f"Invalid node on line {i}: '{raw}' (expected: name x y)")
        name = parts[0]
        try:
            x = float(parts[1]); y = float(parts[2])
        except:
            raise ValueError(f"Invalid coords on line {i}: '{raw}'")
        if name in nodes:
            raise ValueError(f"Duplicate node name '{name}' on line {i}")
        nodes[name] = np.array([x, y], dtype=float)
    if not nodes:
        raise ValueError("No nodes defined.")
    return nodes

def parse_members(text):
# خواندن اعضا: هر خط مانند A-B
    members = []
    lines = text.strip().splitlines()
    for i, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.replace(',', '\n').splitlines() if p.strip()]
        for p in parts:
            s = p.replace(' ', '')
            if '-' not in s:
                raise ValueError(f"Invalid member on line {i}: '{p}' (expected A-B)")
            a,b = s.split('-',1)
            if a==b:
                raise ValueError(f"Member endpoints identical on line {i}: '{p}'")
            members.append((a,b))
    if not members:
        raise ValueError("No members defined.")
    return members

def parse_supports(text):
# خواندن تکیه‌گاه‌ها: نام و نوع یا پرچم‌ها
    supports = {}
    lines = text.strip().splitlines()
    for i, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(',', ' ').split()
        if len(parts) < 2:
            raise ValueError(f"Invalid support on line {i}: '{raw}'")
        name = parts[0]
        if len(parts) == 2:
            typ = parts[1].lower()
            if typ in ('fixed','pinned','pin'):
                supports[name] = (1,1)
            elif typ == 'free':
                supports[name] = (0,0)
            elif typ.startswith('roller-'):
                axis = typ.split('-',1)[1]
                if axis == 'x':
                    supports[name] = (1,0)
                elif axis == 'y':
                    supports[name] = (0,1)
                else:
                    raise ValueError(f"Unknown roller axis on line {i}: '{raw}'")
            else:
                raise ValueError(f"Unknown support type on line {i}: '{raw}'")
        else:
            # پرچم‌های ux uy
            try:
                ux = int(parts[1]); uy = int(parts[2])
            except:
                raise ValueError(f"Invalid support flags on line {i}: '{raw}' (expected 0/1)")
            if ux not in (0,1) or uy not in (0,1):
                raise ValueError(f"Support flags must be 0/1 on line {i}: '{raw}'")
            supports[name] = (ux, uy)
    return supports

def parse_loads(text):
# خواندن نیروها: گره و مقادیر Fx, Fy
    loads = {}
    lines = text.strip().splitlines()
    for i, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.replace(',', ' ').split()
        if len(parts) != 3:
            raise ValueError(f"Invalid load on line {i}: '{raw}' (expected: node Fx Fy)")
        name = parts[0]
        try:
            fx = float(parts[1]); fy = float(parts[2])
        except:
            raise ValueError(f"Invalid load values on line {i}: '{raw}'")
        if name in loads:
            loads[name] += np.array([fx, fy], dtype=float)
        else:
            loads[name] = np.array([fx, fy], dtype=float)
    return loads

# --- ساختن معادلات تعادل (روش مفصل) ---

def build_joint_equations(nodes, members, supports, loads):
# ساخت و برگشت ماتریس معادلات تعادل و لیست نیروها و واکنش‌ها
    node_list = list(nodes.keys())
    node_index = {n:i for i,n in enumerate(node_list)}
    M = len(members)

    # جهت اعضا
    member_dirs = []
    for (a,b) in members:
        if a not in nodes or b not in nodes:
            raise ValueError(f"Member references unknown node: {a}-{b}")
        va = nodes[a]; vb = nodes[b]
        v = vb - va
        L = np.linalg.norm(v)
        if L == 0:
            raise ValueError(f"Zero length member: {a}-{b}")
        l = v / L
        member_dirs.append({'a':a, 'b':b, 'l':l, 'L':L})

    # واکنش‌ها: هر DOF مقید یک متغیر
    react_map = {}
    react_list = []
    for name, flags in supports.items():
        if name not in nodes:
            raise ValueError(f"Support references unknown node: {name}")
        ux, uy = flags
        if ux:
            react_map[(name,'x')] = len(react_list)
            react_list.append((name,'x'))
        if uy:
            react_map[(name,'y')] = len(react_list)
            react_list.append((name,'y'))
    R = len(react_list)

    Nnodes = len(node_list)
    neq = 2 * Nnodes
    nunknown = M + R
    A = np.zeros((neq, nunknown), dtype=float)
    b = np.zeros(neq, dtype=float)

    # طرف دوم معادلات: نیروهای خارجی
    for nname, idx in node_index.items():
        row_x = 2*idx
        row_y = row_x + 1
        load = loads.get(nname, np.array([0.0,0.0]))
        b[row_x] = -load[0]
        b[row_y] = -load[1]

    # مشارکت اعضا
    for k, md in enumerate(member_dirs):
        a = md['a']; bname = md['b']; l = md['l']
        ia = node_index[a]; ib = node_index[bname]
        row_ax = 2*ia; row_ay = row_ax+1
        row_bx = 2*ib; row_by = row_bx+1
        # نیروی مثبت یعنی کشش
        A[row_ax, k] += l[0]
        A[row_ay, k] += l[1]
        A[row_bx, k] += -l[0]
        A[row_by, k] += -l[1]

    # مشارکت واکنش‌ها
    for (node,dir_), ridx in react_map.items():
        ni = node_index[node]
        row_x = 2*ni; row_y = row_x+1
        col = M + ridx
        if dir_ == 'x':
            A[row_x, col] += 1.0
        else:
            A[row_y, col] += 1.0

    return A, b, member_dirs, react_list, node_list

# --- حل دستگاه معادلات ---

def solve_joint_system(A, b):
# حل دستگاه و برگشت جواب
    rankA = np.linalg.matrix_rank(A)
    neq, nunknown = A.shape
    if rankA < min(neq, nunknown):
        raise np.linalg.LinAlgError("Unstable or statically indeterminate truss (matrix rank insufficient).")
    if neq == nunknown:
        x = np.linalg.solve(A, b)
        method = 'solve'
    else:
        x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
        method = 'lstsq'
    return x, method

# --- رسم خرپا ---

def set_axes_equal(ax):
# محورهای رسم را مساوی می‌کند
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim()
    dx = xmax - xmin; dy = ymax - ymin
    size = max(dx, dy)
    if size == 0:
        size = 1.0
    xm = 0.5*(xmax + xmin); ym = 0.5*(ymax + ymin)
    ax.set_xlim(xm - size/2, xm + size/2)
    ax.set_ylim(ym - size/2, ym + size/2)

def plot_truss_2d(ax, nodes, members, loads, react_list, member_dirs, sol_x):
# رسم خرپا و نیروها و واکنش‌ها
    ax.clear()
    coords = np.array(list(nodes.values()))
    xmin, ymin = coords.min(axis=0); xmax, ymax = coords.max(axis=0)
    pad = max(xmax-xmin, ymax-ymin) * 0.2 + 1e-6

    # مقیاس فلش بر اساس ابعاد سازه و بیشینه نیرو
    x_range = xmax - xmin if xmax - xmin > 0 else 1.0
    y_range = ymax - ymin if ymax - ymin > 0 else 1.0
    # Determine max force magnitude for scaling
    max_load = max((np.linalg.norm(v) for v in loads.values()), default=0.0)
    if sol_x is not None and len(sol_x) > len(member_dirs):
        Rvals = sol_x[len(member_dirs):]
        max_reac = max(abs(val) for val in Rvals) if len(Rvals) > 0 else 0.0
    else:
        max_reac = 0.0
    max_force = max(max_load, max_reac, 1.0)
    scale_factor = 0.15 * max(x_range, y_range) / max_force

    # رسم اعضا
    for k, (a,b) in enumerate(members):
        xa = nodes[a]; xb = nodes[b]
        xs = [xa[0], xb[0]]; ys = [xa[1], xb[1]]
        if sol_x is not None:
            Nk = sol_x[k]
            if abs(Nk) < 1e-12:
                color='gray'; lw=1
            elif Nk>0:
                color='red'; lw=2
            else:
                color='blue'; lw=2
            ax.plot(xs, ys, color=color, linewidth=lw)
            mid = ((xa+xb)/2.0)
            ax.text(mid[0], mid[1], f"{Nk:.1f} N", fontsize=8, ha='center', va='center', bbox=dict(facecolor='white', alpha=0.6, pad=1))
        else:
            ax.plot(xs, ys, color='gray', linewidth=1)

    # رسم گره‌ها
    for name, p in nodes.items():
        ax.scatter(p[0], p[1], c='blue', s=40)
        ax.text(p[0], p[1], f" {name}", fontsize=9, va='bottom', ha='left')

    # رسم نیروها (فلش قرمز)
    for name, vec in loads.items():
        p = nodes[name]
        fx, fy = vec
        if abs(fx) < 1e-12 and abs(fy) < 1e-12:
            continue
        ax.arrow(p[0], p[1], fx*scale_factor, fy*scale_factor,
                 head_width=0.03*(xmax-xmin+1e-6), head_length=0.05*(xmax-xmin+1e-6),
                 color='red', length_includes_head=True)
        ax.text(p[0] + fx*scale_factor*0.5, p[1] + fy*scale_factor*0.5,
                f"{fx:.1f},{fy:.1f}", color='darkred', fontsize=8)

    # رسم واکنش‌ها (فلش سبز)
    if sol_x is not None and len(sol_x) > len(member_dirs):
        Rvals = sol_x[len(member_dirs):]
        for ridx, (node, dir_) in enumerate(react_list):
            val = Rvals[ridx]
            p = nodes[node]
            if dir_ == 'x':
                ax.arrow(p[0], p[1], val*scale_factor, 0,
                         head_width=0.03*(xmax-xmin+1e-6),
                         head_length=0.05*(xmax-xmin+1e-6),
                         color='green', length_includes_head=True)
                ax.text(p[0]+val*scale_factor*0.5, p[1], f"R_{node}_x={val:.1f}", color='darkgreen', fontsize=8)
            else:
                ax.arrow(p[0], p[1], 0, val*scale_factor,
                         head_width=0.03*(xmax-xmin+1e-6),
                         head_length=0.05*(xmax-xmin+1e-6),
                         color='green', length_includes_head=True)
                ax.text(p[0], p[1]+val*scale_factor*0.5, f"R_{node}_y={val:.1f}", color='darkgreen', fontsize=8)

    ax.set_xlabel('X'); ax.set_ylabel('Y')
    set_axes_equal(ax)
    ax.set_xlim(xmin-pad, xmax+pad); ax.set_ylim(ymin-pad, ymax+pad)
    ax.set_title('2D Truss (Method of Joints) — Red=tension, Blue=compression')

# --- رابط کاربری ---

class Truss2DApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("2D Truss - Method of Joints")
        self.build_ui()

    def build_ui(self):
        frm = ttk.Frame(self.root, padding=6)
        frm.pack(fill='both', expand=True)

        # ورودی‌ها سمت چپ
        left = ttk.Frame(frm)
        left.pack(side='left', fill='y', padx=6, pady=6)

        ttk.Label(left, text="Nodes (name x y):").pack(anchor='w')
        self.txt_nodes = scrolledtext.ScrolledText(left, width=30, height=8)
        self.txt_nodes.pack()
        self.txt_nodes.insert('1.0', "A 0 0\nB 2 0\nC 1 1\n")

        ttk.Label(left, text="Members (A-B per line):").pack(anchor='w', pady=(6,0))
        self.txt_members = scrolledtext.ScrolledText(left, width=30, height=6)
        self.txt_members.pack()
        self.txt_members.insert('1.0', "A-B\nA-C\nB-C\n")

        ttk.Label(left, text="Supports (name fixed / name ux uy):").pack(anchor='w', pady=(6,0))
        self.txt_supports = scrolledtext.ScrolledText(left, width=30, height=5)
        self.txt_supports.pack()
        self.txt_supports.insert('1.0', "A fixed\nB 1 1\n")

        ttk.Label(left, text="Loads (node Fx Fy):").pack(anchor='w', pady=(6,0))
        self.txt_loads = scrolledtext.ScrolledText(left, width=30, height=5)
        self.txt_loads.pack()
        self.txt_loads.insert('1.0', "C 0 -500\n")

        btn_frame = ttk.Frame(left)
        btn_frame.pack(pady=8, fill='x')
        ttk.Button(btn_frame, text="Solve & Plot", command=self.solve_and_plot).pack(side='left', padx=4)
        ttk.Button(btn_frame, text="Clear", command=self.clear_all).pack(side='left', padx=4)
        ttk.Button(btn_frame, text="Sample unstable", command=self.set_sample_unstable).pack(side='left', padx=4)

        # رسم سمت راست
        right = ttk.Frame(frm)
        right.pack(side='left', fill='both', expand=True, padx=6, pady=6)
        self.fig = Figure(figsize=(6,6))
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

    def set_sample_unstable(self):
        # نمونه خرپای ناپایدار
        self.txt_nodes.delete('1.0','end'); self.txt_nodes.insert('1.0', "A 0 0\nB 2 0\nC 1 1\n")
        self.txt_members.delete('1.0','end'); self.txt_members.insert('1.0', "A-B\nA-C\nB-C\n")
        self.txt_supports.delete('1.0','end'); self.txt_supports.insert('1.0', "A fixed\nB 0 1\n")
        self.txt_loads.delete('1.0','end'); self.txt_loads.insert('1.0', "C 0 -500\n")

    def clear_all(self):
        # پاک کردن همه ورودی‌ها و رسم
        self.txt_nodes.delete('1.0','end')
        self.txt_members.delete('1.0','end')
        self.txt_supports.delete('1.0','end')
        self.txt_loads.delete('1.0','end')
        self.ax.clear(); self.canvas.draw()

    def solve_and_plot(self):
        # حل و رسم خرپا
        try:
            nodes = parse_nodes(self.txt_nodes.get('1.0', 'end'))
            members = parse_members(self.txt_members.get('1.0', 'end'))
            supports = parse_supports(self.txt_supports.get('1.0', 'end'))
            loads = parse_loads(self.txt_loads.get('1.0', 'end'))

            # ساخت معادلات
            A, b, member_dirs, react_list, node_list = build_joint_equations(nodes, members, supports, loads)

            # بررسی پایداری
            rank = np.linalg.matrix_rank(A)
            neq, nunknown = A.shape
            if rank < min(neq, nunknown):
                messagebox.showerror("Unstable", "Truss is unstable or statically indeterminate (rank insufficient).")
                plot_truss_2d(self.ax, nodes, members, loads, react_list, member_dirs, None)
                self.canvas.draw()
                return

            # حل دستگاه
            x, method = solve_joint_system(A, b)

            # نیروهای اعضا و واکنش‌ها
            M = len(members)
            member_forces = x[:M]
            reaction_vals = x[M:] if len(x)>M else np.array([])

            # نمایش نتیجه: فقط نیروهای اعضا
            lines = ["Member forces (positive = tension):"]
            for k, (a,bname) in enumerate(members):
                val = member_forces[k]
                typ = "Tension" if val > 1e-9 else "Compression" if val < -1e-9 else "Zero"
                lines.append(f"{a}-{bname}: {val:.3f} N ({typ})")
            messagebox.showinfo("Member Forces", "\n".join(lines))

            # رسم با جواب
            plot_truss_2d(self.ax, nodes, members, loads, react_list, member_dirs, x)
            self.canvas.draw()

        except Exception as e:
            messagebox.showerror("Error", f"{e}")

def main():
    # اجرای برنامه اصلی
    app = Truss2DApp()
    app.root.geometry("1000x600")
    app.root.mainloop()

if __name__ == "__main__":
    main()