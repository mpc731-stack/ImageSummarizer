import os
import sys
import sqlite3
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import easyocr
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

def get_base_path():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

BASE_DIR = get_base_path()
DB_NAME = os.path.join(BASE_DIR, "offline_images_index.db")
MODELS_DIR = os.path.join(BASE_DIR, "local_models")

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS images
                 (path TEXT PRIMARY KEY, filename TEXT, summary TEXT)''')
    conn.commit()
    conn.close()

class OfflineImageSearchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("الباحث الذكي وملخص الصور (بدون إنترنت 100%)")
        self.root.geometry("920x630")
        
        self.reader = None
        self.processor = None
        self.blip_model = None
        self.models_loaded = False

        init_db()
        self.setup_ui()
        threading.Thread(target=self.load_local_models, daemon=True).start()

    def setup_ui(self):
        top_frame = tk.Frame(self.root, pady=10, padx=10)
        top_frame.pack(fill=tk.X)

        self.btn_folder = tk.Button(
            top_frame, text="📁 اختر مجلد الصور وفهرسته",
            command=self.select_folder, bg="#16a34a", fg="white",
            font=("Arial", 10, "bold"), state=tk.DISABLED
        )
        self.btn_folder.pack(side=tk.LEFT, padx=5)

        self.btn_export = tk.Button(
            top_frame, text="📊 تصدير إلى Excel",
            command=self.export_to_excel, bg="#0284c7", fg="white",
            font=("Arial", 10, "bold")
        )
        self.btn_export.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="جاري تهيئة نماذج الذكاء الاصطناعي المحلية...")
        tk.Label(top_frame, textvariable=self.status_var, fg="#1f2937", font=("Arial", 9, "bold")).pack(side=tk.RIGHT, padx=10)

        search_frame = tk.Frame(self.root, pady=10, padx=10)
        search_frame.pack(fill=tk.X)

        tk.Label(search_frame, text="🔍 ابحث بالنص أو الوصف:", font=("Arial", 11, "bold")).pack(side=tk.RIGHT)
        self.search_var = tk.StringVar()
        self.search_var.trace("w", lambda *args: self.search_images())
        search_entry = tk.Entry(search_frame, textvariable=self.search_var, font=("Arial", 11), justify="right")
        search_entry.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=10)

        main_frame = tk.Frame(self.root, padx=10, pady=5)
        main_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("filename", "summary")
        self.tree = ttk.Treeview(main_frame, columns=columns, show="headings")
        self.tree.heading("filename", text="اسم الصورة")
        self.tree.heading("summary", text="الملخص المحلي (وصف + نصوص مستخرجة)")
        self.tree.column("filename", width=180, anchor="e")
        self.tree.column("summary", width=470, anchor="e")
        self.tree.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.on_select_image)
        self.tree.bind("<Double-1>", self.open_original_image)

        preview_frame = tk.Frame(main_frame, width=230, bg="#f3f4f6", relief=tk.SUNKEN, bd=1)
        preview_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        preview_frame.pack_propagate(False)

        self.img_label = tk.Label(preview_frame, text="معاينة الصورة", bg="#f3f4f6")
        self.img_label.pack(pady=10)

        self.detail_text = tk.Text(preview_frame, wrap=tk.WORD, height=14, font=("Arial", 9), bg="#f3f4f6", bd=0)
        self.detail_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.search_images()

    def load_local_models(self):
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
            ocr_dir = os.path.join(MODELS_DIR, "easyocr")
            blip_dir = os.path.join(MODELS_DIR, "blip")

            self.reader = easyocr.Reader(['ar', 'en'], gpu=torch.cuda.is_available(), model_storage_directory=ocr_dir)

            model_name = "Salesforce/blip-image-captioning-base"
            self.processor = BlipProcessor.from_pretrained(model_name, cache_dir=blip_dir)
            self.blip_model = BlipForConditionalGeneration.from_pretrained(model_name, cache_dir=blip_dir)

            self.models_loaded = True
            self.root.after(0, lambda: self.btn_folder.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.status_var.set("جاهز للعمل بدون إنترنت! اختر مجلداً للفهرسة أو ابحث فوراً."))
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"خطأ في تحميل النماذج المحلية: {e}"))

    def select_folder(self):
        if not self.models_loaded:
            messagebox.showinfo("انتظر قليلاً", "لا يزال البرنامج يجهز النماذج المحلية في الذاكرة.")
            return
        folder = filedialog.askdirectory()
        if folder:
            threading.Thread(target=self.process_folder, args=(folder,), daemon=True).start()

    def analyze_image_locally(self, image_path):
        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(img, return_tensors="pt")
        out = self.blip_model.generate(**inputs, max_new_tokens=40)
        visual_desc = self.processor.decode(out[0], skip_special_tokens=True)

        ocr_results = self.reader.readtext(image_path, detail=0)
        extracted_text = " ".join(ocr_results).strip()

        summary_parts = [f"[وصف الصورة: {visual_desc}]"]
        if extracted_text:
            summary_parts.append(f"[نصوص مقروءة: {extracted_text}]")
        return " | ".join(summary_parts)

    def process_folder(self, folder):
        valid_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
        files = [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs if f.lower().endswith(valid_exts)]
        
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()

        for idx, path in enumerate(files, 1):
            c.execute("SELECT path FROM images WHERE path=?", (path,))
            if c.fetchone():
                continue

            self.status_var.set(f"تحليل محلي ({idx}/{len(files)}): {os.path.basename(path)}...")
            try:
                summary = self.analyze_image_locally(path)
                c.execute("INSERT OR REPLACE INTO images VALUES (?, ?, ?)", (path, os.path.basename(path), summary))
                conn.commit()
                self.root.after(0, self.search_images)
            except Exception as e:
                print(f"Error processing {path}: {e}")

        conn.close()
        self.status_var.set(f"اكتملت الفهرسة المحلية بنجاح! ({len(files)} صورة).")

    def search_images(self):
        query = self.search_var.get().strip()
        for row in self.tree.get_children():
            self.tree.delete(row)

        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        if query:
            c.execute("SELECT path, filename, summary FROM images WHERE summary LIKE ? OR filename LIKE ?", (f"%{query}%", f"%{query}%"))
        else:
            c.execute("SELECT path, filename, summary FROM images")
        
        for path, filename, summary in c.fetchall():
            self.tree.insert("", tk.END, values=(filename, summary), tags=(path,))
        conn.close()

    def export_to_excel(self):
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        query = self.search_var.get().strip()
        
        if query:
            c.execute("SELECT filename, summary, path FROM images WHERE summary LIKE ? OR filename LIKE ?", (f"%{query}%", f"%{query}%"))
        else:
            c.execute("SELECT filename, summary, path FROM images")
        rows = c.fetchall()
        conn.close()

        if not rows:
            messagebox.showinfo("لا توجد بيانات", "لا توجد صور مفهرسة لتصديرها حالياً.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("ملفات Excel", "*.xlsx")],
            initialfile="ملخص_وفهرس_الصور.xlsx",
            title="حفظ التقرير بصيغة Excel"
        )
        if not file_path:
            return

        try:
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "فهرس الصور"
            ws.views.sheetView[0].rightToLeft = True

            header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
            header_font = Font(name="Arial", size=12, bold=True, color="FFFFFF")
            cell_font = Font(name="Arial", size=11)
            link_font = Font(name="Arial", size=11, color="0563C1", underline="single")
            thin_border = Border(
                left=Side(style='thin', color='D1D5DB'),
                right=Side(style='thin', color='D1D5DB'),
                top=Side(style='thin', color='D1D5DB'),
                bottom=Side(style='thin', color='D1D5DB')
            )

            headers = ["م", "اسم الصورة", "الملخص والمحتوى المستخرج", "مسار الصورة (اضغط للفتح)"]
            ws.append(headers)
            ws.row_dimensions[1].height = 28

            for col_num in range(1, 5):
                cell = ws.cell(row=1, column=col_num)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
                cell.border = thin_border

            for idx, (filename, summary, path) in enumerate(rows, start=1):
                row_num = idx + 1
                ws.append([idx, filename, summary, path])

                c1 = ws.cell(row=row_num, column=1)
                c2 = ws.cell(row=row_num, column=2)
                c3 = ws.cell(row=row_num, column=3)
                c4 = ws.cell(row=row_num, column=4)

                c1.alignment = Alignment(horizontal="center", vertical="center")
                c2.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True)
                c3.alignment = Alignment(horizontal="right", vertical="center", wrap_text=True)
                c4.alignment = Alignment(horizontal="left", vertical="center")

                c1.font = cell_font
                c2.font = Font(name="Arial", size=11, bold=True)
                c3.font = cell_font
                c4.font = link_font
                c4.hyperlink = path

                for c in (c1, c2, c3, c4):
                    c.border = thin_border

            ws.column_dimensions["A"].width = 8
            ws.column_dimensions["B"].width = 30
            ws.column_dimensions["C"].width = 75
            ws.column_dimensions["D"].width = 45

            wb.save(file_path)
            messagebox.showinfo("تم التصدير بنجاح", f"تم حفظ ملف Excel المنسق بنجاح:\n{file_path}")
        except Exception as e:
            messagebox.showerror("خطأ في التصدير", f"تعذر حفظ الملف:\n{e}")

    def on_select_image(self, event):
        selected = self.tree.selection()
        if not selected:
            return
        path = self.tree.item(selected[0], "tags")[0]
        summary = self.tree.item(selected[0], "values")[1]

        self.detail_text.delete("1.0", tk.END)
        self.detail_text.insert(tk.END, summary)

        if os.path.exists(path):
            img = Image.open(path)
            img.thumbnail((200, 200))
            photo = ImageTk.PhotoImage(img)
            self.img_label.config(image=photo, text="")
            self.img_label.image = photo

    def open_original_image(self, event):
        selected = self.tree.selection()
        if selected:
            path = self.tree.item(selected[0], "tags")[0]
            if os.path.exists(path):
                os.startfile(path)

if __name__ == "__main__":
    root = tk.Tk()
    app = OfflineImageSearchApp(root)
    root.mainloop()
