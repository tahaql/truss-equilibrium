import tkinter as tk
from tkinter import messagebox, scrolledtext
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
warnings.filterwarnings('ignore')

class TrussAnalyzer:
    def __init__(self):
        self.nodes = {}  # {name: [x, y, z]}
        self.members = []  # [(node1, node2)]
        self.supports = {}  # {node: [constraint_x, constraint_y, constraint_z]}
        self.loads = {}  # {node: [Fx, Fy, Fz]}
        self.E = 200e9  # Young's modulus (Pa)
        self.A = 0.01  # Cross-sectional area (m²)
        
    # این تابع اطلاعات گره‌ها رو از ورودی می‌خونه و ذخیره می‌کنه
    def parse_nodes(self, text):
        self.nodes = {}
        lines = text.strip().split('\n')
        for line in lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 4:
                    name = parts[0]
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    self.nodes[name] = [x, y, z]
                    
    # این تابع اعضا رو به صورت node1-node2 می‌گیره و ذخیره می‌کنه
    def parse_members(self, text):
        self.members = []
        lines = text.strip().split('\n')
        for line in lines:
            if line.strip():
                if '-' in line:
                    node1, node2 = line.strip().split('-')
                    self.members.append((node1, node2))
                    
    # این تابع تکیه‌گاه‌ها رو از ورودی می‌گیره و به صورت محدودیت ذخیره می‌کنه
    def parse_supports(self, text):
        self.supports = {}
        lines = text.strip().split('\n')
        for line in lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 2:
                    node = parts[0]
                    if parts[1].lower() == 'fixed':
                        self.supports[node] = [1, 1, 1]  # Fixed in all directions
                    elif parts[1].lower().startswith('roller'):
                        # roller-x, roller-y, roller-z
                        constraints = [0, 0, 0]
                        if 'x' in parts[1].lower():
                            constraints[0] = 1
                        if 'y' in parts[1].lower():
                            constraints[1] = 1
                        if 'z' in parts[1].lower():
                            constraints[2] = 1
                        self.supports[node] = constraints
                    elif len(parts) >= 4:
                        # Explicit constraints: node 1 0 1
                        constraints = [int(parts[1]), int(parts[2]), int(parts[3])]
                        self.supports[node] = constraints
                        
    # این تابع بارهای خارجی رو می‌خونه و برای هر گره ذخیره می‌کنه
    def parse_loads(self, text):
        self.loads = {}
        lines = text.strip().split('\n')
        for line in lines:
            if line.strip():
                parts = line.split()
                if len(parts) >= 4:
                    node = parts[0]
                    fx, fy, fz = float(parts[1]), float(parts[2]), float(parts[3])
                    self.loads[node] = [fx, fy, fz]
                    
    # این تابع چک می‌کنه که همه گره‌ها و اعضا و بارها درست وارد شده باشن
    def validate_input(self):
        for node1, node2 in self.members:
            if node1 not in self.nodes:
                raise ValueError(f"Node {node1} referenced in members but not defined")
            if node2 not in self.nodes:
                raise ValueError(f"Node {node2} referenced in members but not defined")
                
        # Check if support nodes exist
        for node in self.supports:
            if node not in self.nodes:
                raise ValueError(f"Node {node} referenced in supports but not defined")
                
        # Check if load nodes exist
        for node in self.loads:
            if node not in self.nodes:
                raise ValueError(f"Node {node} referenced in loads but not defined")
                
    # این تابع ماتریس سختی کلی رو می‌سازه (برای روش‌های دیگه)
    def assemble_stiffness_matrix(self):
        n_nodes = len(self.nodes)
        n_dof = 3 * n_nodes
        K = np.zeros((n_dof, n_dof))
        
        # Create node index mapping
        node_list = list(self.nodes.keys())
        node_index = {node: i for i, node in enumerate(node_list)}
        
        # برای هر عضو، سختی رو حساب می‌کنیم و به ماتریس کلی اضافه می‌کنیم
        for node1, node2 in self.members:
            i1, i2 = node_index[node1], node_index[node2]
            
            # Get coordinates
            x1, y1, z1 = self.nodes[node1]
            x2, y2, z2 = self.nodes[node2]
            
            # طول و جهت هر عضو رو حساب می‌کنیم
            dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
            L = np.sqrt(dx**2 + dy**2 + dz**2)
            
            if L == 0:
                continue
                
            cx, cy, cz = dx/L, dy/L, dz/L
            
            # ضریب سختی عضو
            k = self.E * self.A / L
            
            # بردار کسینوس جهت‌ها
            T = np.array([cx, cy, cz])
            
            # ماتریس سختی محلی به مختصات کلی
            Ke = k * np.outer(np.concatenate([T, -T]), np.concatenate([T, -T]))
            
            # شماره درجات آزادی گره‌ها
            dof1 = [3*i1, 3*i1+1, 3*i1+2]
            dof2 = [3*i2, 3*i2+1, 3*i2+2]
            dofs = dof1 + dof2
            
            # به ماتریس کلی اضافه می‌کنیم
            for i, gi in enumerate(dofs):
                for j, gj in enumerate(dofs):
                    K[gi, gj] += Ke[i, j]
                    
        self.K_original = K.copy()
        self.node_list = node_list
        return K, node_list
        
    # این تابع شرایط مرزی (تکیه‌گاه‌ها) رو اعمال می‌کنه
    def apply_boundary_conditions(self, K, F):
        n_nodes = len(self.nodes)
        constrained_dofs = []
        
        for node, constraints in self.supports.items():
            node_idx = self.node_list.index(node)
            for i, constraint in enumerate(constraints):
                if constraint == 1:  # Constrained
                    dof = 3 * node_idx + i
                    constrained_dofs.append(dof)
                    
        # Create reduced system
        all_dofs = list(range(3 * n_nodes))
        free_dofs = [dof for dof in all_dofs if dof not in constrained_dofs]
        
        K_reduced = K[np.ix_(free_dofs, free_dofs)]
        F_reduced = F[free_dofs]
        
        return K_reduced, F_reduced, free_dofs, constrained_dofs
        
    # این تابع خرپا رو با روش گره‌ها حل می‌کنه و نیروی اعضا و عکس‌العمل‌ها رو میده
    def solve(self):
        try:
            self.validate_input()

            # Node & member lists
            node_list = list(self.nodes.keys())
            self.node_list = node_list  # used by plotting and results
            n_nodes = len(node_list)
            n_members = len(self.members)

            # به ازای هر درجه آزادی مقید، یک مجهول عکس‌العمل در نظر می‌گیریم
            reaction_index_map = {}  # key: (node, dof) -> reaction_var_index
            ridx = 0
            for node in node_list:
                constraints = self.supports.get(node, [0, 0, 0])
                for dof in range(3):
                    if constraints[dof] == 1:
                        reaction_index_map[(node, dof)] = ridx
                        ridx += 1
            n_reactions = ridx

            # ماتریس معادلات تعادل رو می‌سازیم
            n_eq = 3 * n_nodes
            n_vars = n_members + n_reactions  # member forces then reaction vars
            A = np.zeros((n_eq, n_vars))
            b = np.zeros(n_eq)

            # جهت و طول هر عضو رو از قبل حساب می‌کنیم
            member_dirs = []
            member_lengths = []
            for (n1, n2) in self.members:
                x1, y1, z1 = self.nodes[n1]
                x2, y2, z2 = self.nodes[n2]
                dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
                L = np.sqrt(dx*dx + dy*dy + dz*dz)
                if L == 0:
                    member_dirs.append((0.0, 0.0, 0.0))
                    member_lengths.append(0.0)
                else:
                    member_dirs.append((dx/L, dy/L, dz/L))
                    member_lengths.append(L)

            # ماتریس A و بردار b رو پر می‌کنیم
            for i, node in enumerate(node_list):
                # سمت راست: بار خارجی روی گره (جمع نیروها صفر)
                load = self.loads.get(node, [0.0, 0.0, 0.0])
                b[3*i:3*i+3] = -np.array(load, dtype=float)

                # سهم هر عضو
                for m_idx, (n1, n2) in enumerate(self.members):
                    cx, cy, cz = member_dirs[m_idx]
                    if member_lengths[m_idx] == 0:
                        continue
                    if node == n1:
                        # اگر گره اول باشه، +T * جهت رو اضافه می‌کنیم
                        A[3*i + 0, m_idx] += cx
                        A[3*i + 1, m_idx] += cy
                        A[3*i + 2, m_idx] += cz
                    elif node == n2:
                        # اگر گره دوم باشه، -T * جهت
                        A[3*i + 0, m_idx] -= cx
                        A[3*i + 1, m_idx] -= cy
                        A[3*i + 2, m_idx] -= cz

                # سهم عکس‌العمل‌ها
                for dof in range(3):
                    key = (node, dof)
                    if key in reaction_index_map:
                        col = n_members + reaction_index_map[key]
                        A[3*i + dof, col] = 1.0

            # یه چک سریع برای معین بودن سازه (فقط برای اطلاع)
            m = n_members
            r = n_reactions
            j = n_nodes
            if m + r != 3 * j:
                # not necessarily an error, but likely statically indeterminate or unstable
                # We'll still try to solve with least-squares and warn if rank is inadequate.
                pass

            # دستگاه معادلات رو حل می‌کنیم
            rankA = np.linalg.matrix_rank(A)
            # If square and full-rank use direct solve for speed/accuracy
            if A.shape[0] == A.shape[1] and rankA == A.shape[0]:
                x = np.linalg.solve(A, b)
            else:
                # use least-squares (handles over/under-determined; returns minimum-norm solution)
                x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

            # نیروهای اعضا و عکس‌العمل‌ها رو جدا می‌کنیم
            member_forces = x[:n_members].astype(float).tolist()
            reaction_vars = x[n_members:]

            # بردار عکس‌العمل رو کامل می‌سازیم (درجات آزادی آزاد صفر)
            reactions = np.zeros(3 * n_nodes)
            for (node, dof), rid in reaction_index_map.items():
                node_idx = node_list.index(node)
                reactions[3*node_idx + dof] = float(reaction_vars[rid])

            # نتایج رو ذخیره می‌کنیم برای نمایش
            self.member_forces = member_forces
            self.reactions = reactions
            # روش گره‌ها جابجایی نمی‌ده، پس صفر می‌ذاریم
            self.displacements = np.zeros(3 * n_nodes)

            # چک ساده پایداری
            if rankA < min(A.shape):
                raise np.linalg.LinAlgError("Rank-deficient equilibrium matrix: structure may be unstable or reaction set insufficient.")

            return member_forces

        except Exception as e:
            raise e
            
    # این تابع نتایج رو به صورت سه‌بعدی نشون می‌ده
    def plot_results(self):
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot nodes
        for name, coords in self.nodes.items():
            x, y, z = coords
            ax.scatter(x, y, z, c='blue', s=100)
            ax.text(x, y, z, f'  {name}', fontsize=10)

        # اعضا رو با رنگ‌های مختلف (کشش، فشار، صفر) نشون می‌دیم
        max_force = max(abs(f) for f in self.member_forces) if self.member_forces else 1

        for i, (node1, node2) in enumerate(self.members):
            x1, y1, z1 = self.nodes[node1]
            x2, y2, z2 = self.nodes[node2]

            force = self.member_forces[i] if i < len(self.member_forces) else 0

            # رنگ‌بندی نیروها
            if abs(force) < max_force * 0.01:  # Nearly zero
                color = 'gray'
                linewidth = 1
            elif force > 0:  # Tension
                color = 'red'
                linewidth = 2
            else:  # Compression
                color = 'blue'
                linewidth = 2

            ax.plot([x1, x2], [y1, y2], [z1, z2], color=color, linewidth=linewidth)

            # مقدار نیرو رو وسط عضو می‌نویسیم
            mid_x, mid_y, mid_z = (x1 + x2)/2, (y1 + y2)/2, (z1 + z2)/2
            ax.text(mid_x, mid_y, mid_z, f'{force:.0f}N', fontsize=8,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

        # پیکان بارها و عکس‌العمل‌ها رو با مقیاس مناسب می‌کشیم
        max_coord = max(max(abs(coord) for coords in self.nodes.values() for coord in coords), 1)
        max_force_for_scale = max(max(abs(f) for f in self.member_forces), 1)
        scale_factor = 0.2 * max_coord / max_force_for_scale

        # بارهای خارجی رو با پیکان قرمز نشون می‌دیم
        for node, load in self.loads.items():
            x, y, z = self.nodes[node]
            fx, fy, fz = load
            if any(abs(f) > 0 for f in load):
                ax.quiver(x, y, z, fx*scale_factor, fy*scale_factor, fz*scale_factor,
                          color='red', arrow_length_ratio=0.2, linewidth=2)

        # عکس‌العمل‌ها رو با پیکان سبز نشون می‌دیم
        for node, constraints in self.supports.items():
            if node in self.loads or any(constraints):
                node_idx = self.node_list.index(node)
                rx = self.reactions[3*node_idx]
                ry = self.reactions[3*node_idx+1]
                rz = self.reactions[3*node_idx+2]
                x, y, z = self.nodes[node]
                # Only show significant reactions
                if max(abs(rx), abs(ry), abs(rz)) > max(self.member_forces)*0.01:
                    ax.quiver(x, y, z, rx*scale_factor, ry*scale_factor, rz*scale_factor,
                              color='green', arrow_length_ratio=0.2, linewidth=2)

        # برچسب محور و عنوان
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D Truss Analysis Results\nRed: Tension, Blue: Compression, Gray: Zero\nRed Arrows: Loads, Green Arrows: Reactions')

        # Set equal aspect ratio
        max_range = max(max(abs(coord) for coords in self.nodes.values() for coord in coords), 1)
        ax.set_xlim([-max_range, max_range])
        ax.set_ylim([-max_range, max_range])
        ax.set_zlim([-max_range, max_range])

        plt.tight_layout()
        plt.show()
        
    # این تابع متن نتایج رو برای نمایش برمی‌گردونه
    def get_results_text(self):
        results = "=== TRUSS ANALYSIS RESULTS ===\n\n"
        
        # Member forces
        results += "MEMBER FORCES:\n"
        results += "-" * 40 + "\n"
        for i, (node1, node2) in enumerate(self.members):
            force = self.member_forces[i] if i < len(self.member_forces) else 0
            status = "Tension" if force > 0 else "Compression" if force < 0 else "Zero"
            results += f"{node1}-{node2}: {force:.1f} N ({status})\n"
            
        results += "\n"
        
        # Support reactions
        results += "SUPPORT REACTIONS:\n"
        results += "-" * 40 + "\n"
        for node, constraints in self.supports.items():
            if any(constraints):
                node_idx = self.node_list.index(node)
                rx = self.reactions[3*node_idx]
                ry = self.reactions[3*node_idx+1]
                rz = self.reactions[3*node_idx+2]
                results += f"Node {node}: Rx={rx:.1f} N, Ry={ry:.1f} N, Rz={rz:.1f} N\n"
            
        return results
    

class TrussGUI:
    def __init__(self):
        self.analyzer = TrussAnalyzer()
        self.setup_gui()
        
    # این تابع ظاهر برنامه رو می‌سازه
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("3D Truss Analyzer")
        self.root.geometry("800x600")
        
        # Main frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Input frame
        input_frame = tk.Frame(main_frame)
        input_frame.pack(fill=tk.BOTH, expand=True)
        
        # Nodes input
        tk.Label(input_frame, text="Nodes (name x y z):").grid(row=0, column=0, sticky="nw", padx=5)
        self.nodes_text = scrolledtext.ScrolledText(input_frame, height=6, width=30)
        self.nodes_text.grid(row=1, column=0, padx=5, pady=2, sticky="nsew")
        self.nodes_text.insert(tk.END, "A 0 0 0\nB 3 0 0\nC 3 3 0\nD 0 3 0\nE 1.5 1.5 2")
        
        # Members input
        tk.Label(input_frame, text="Members (node1-node2):").grid(row=0, column=1, sticky="nw", padx=5)
        self.members_text = scrolledtext.ScrolledText(input_frame, height=6, width=20)
        self.members_text.grid(row=1, column=1, padx=5, pady=2, sticky="nsew")
        self.members_text.insert(tk.END, "A-B\nB-C\nC-D\nD-A\nA-E\nB-E\nC-E\nD-E")
        
        # Supports input
        tk.Label(input_frame, text="Supports (node type/constraints):").grid(row=2, column=0, sticky="nw", padx=5)
        self.supports_text = scrolledtext.ScrolledText(input_frame, height=6, width=30)
        self.supports_text.grid(row=3, column=0, padx=5, pady=2, sticky="nsew")
        self.supports_text.insert(tk.END, "A fixed\nB 1 1 1\nD 1 1 1")
        
        # Loads input
        tk.Label(input_frame, text="Loads (node Fx Fy Fz):").grid(row=2, column=1, sticky="nw", padx=5)
        self.loads_text = scrolledtext.ScrolledText(input_frame, height=6, width=20)
        self.loads_text.grid(row=3, column=1, padx=5, pady=2, sticky="nsew")
        self.loads_text.insert(tk.END, "E 0 0 -1000")
        
        # Configure grid weights
        input_frame.grid_columnconfigure(0, weight=1)
        input_frame.grid_columnconfigure(1, weight=1)
        input_frame.grid_rowconfigure(1, weight=1)
        input_frame.grid_rowconfigure(3, weight=1)
        
        # Button frame
        button_frame = tk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        # Solve button
        solve_button = tk.Button(button_frame, text="Solve & Plot", command=self.solve_and_plot,
                                bg='lightgreen', font=('Arial', 12, 'bold'))
        solve_button.pack(side=tk.LEFT, padx=5)
        
        # Results button
        results_button = tk.Button(button_frame, text="Show Results", command=self.show_results,
                                  bg='lightblue', font=('Arial', 12))
        results_button.pack(side=tk.LEFT, padx=5)
        
        # Clear button
        clear_button = tk.Button(button_frame, text="Clear All", command=self.clear_all,
                                bg='lightcoral', font=('Arial', 12))
        clear_button.pack(side=tk.LEFT, padx=5)
        
    # این تابع بعد از زدن دکمه حل، خرپا رو حل می‌کنه و نیروها رو نشون می‌ده و رسم می‌کنه
    def solve_and_plot(self):
        try:
            # Parse inputs
            self.analyzer.parse_nodes(self.nodes_text.get("1.0", tk.END))
            self.analyzer.parse_members(self.members_text.get("1.0", tk.END))
            self.analyzer.parse_supports(self.supports_text.get("1.0", tk.END))
            self.analyzer.parse_loads(self.loads_text.get("1.0", tk.END))

            # Solve and get only member forces
            member_forces = self.analyzer.solve()

            # Show member forces in a message box
            force_lines = []
            for i, (node1, node2) in enumerate(self.analyzer.members):
                force = member_forces[i] if i < len(member_forces) else 0
                status = "Tension" if force > 0 else "Compression" if force < 0 else "Zero"
                force_lines.append(f"{node1}-{node2}: {force:.1f} N ({status})")
            msg = "Member Forces:\n" + "\n".join(force_lines)
            messagebox.showinfo("Member Forces", msg)

            # Plot
            self.analyzer.plot_results()

        except np.linalg.LinAlgError:
            messagebox.showerror("Error", "Unstable structure - check supports or connectivity!")
        except Exception as e:
            messagebox.showerror("Error", f"Error: {str(e)}")
            
    # این تابع نتایج رو به صورت عددی توی یه پنجره جدید نشون می‌ده
    def show_results(self):
        try:
            if not hasattr(self.analyzer, 'member_forces'):
                messagebox.showwarning("Warning", "Please solve the structure first!")
                return
                
            # Create results window
            results_window = tk.Toplevel(self.root)
            results_window.title("Analysis Results")
            results_window.geometry("600x500")
            
            # Results text
            results_text = scrolledtext.ScrolledText(results_window, wrap=tk.WORD)
            results_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # Insert results
            results_text.insert(tk.END, self.analyzer.get_results_text())
            results_text.config(state=tk.DISABLED)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error showing results: {str(e)}")
            
    # این تابع همه ورودی‌ها رو پاک می‌کنه
    def clear_all(self):
        self.nodes_text.delete("1.0", tk.END)
        self.members_text.delete("1.0", tk.END)
        self.supports_text.delete("1.0", tk.END)
        self.loads_text.delete("1.0", tk.END)
        
    # این تابع برنامه رو اجرا می‌کنه
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    # اجرای برنامه
    app = TrussGUI()
    app.run()