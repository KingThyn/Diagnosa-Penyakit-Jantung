"""Tkinter desktop GUI for the Heart Disease Diagnosis FastAPI + Supabase application."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable
import httpx

IS_FROZEN = getattr(sys, "frozen", False)
PROJECT_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# Modern Medical Dashboard Theme (Neurone Style)
THEME = {
    "bg_app": "#F4F7FC",
    "bg_sidebar": "#FFFFFF",
    "bg_card": "#FFFFFF",
    "bg_card_blue": "#EEF5FF",
    "bg_hero": "#F7FAFF",
    "bg_input": "#F8FAFC",
    "border": "#E2E8F0",
    "border_blue": "#CFE0FA",
    "primary": "#1D6FF2",
    "primary_hover": "#1558C8",
    "primary_light": "#EFF6FF",
    "text_dark": "#0F172A",
    "text_body": "#334155",
    "text_muted": "#64748B",
    "danger": "#EF4444",
    "danger_bg": "#FEE2E2",
    "danger_text": "#B91C1C",
    "success": "#10B981",
    "success_bg": "#DCFCE7",
    "success_text": "#15803D",
    "warning": "#F59E0B",
    "warning_bg": "#FEF3C7",
    "warning_text": "#92400E",
    "neutral_bg": "#E2E8F0",
}

HIGH_RISK_SAMPLE: dict[str, int | float] = {
    "age": 67,
    "sex": 1,
    "cp": 0,
    "trestbps": 160,
    "chol": 286,
    "fbs": 1,
    "restecg": 2,
    "thalach": 108,
    "exang": 1,
    "oldpeak": 3.5,
    "slope": 2,
    "ca": 3,
    "thal": 2,
}

LOW_RISK_SAMPLE: dict[str, int | float] = {
    "age": 38,
    "sex": 0,
    "cp": 2,
    "trestbps": 115,
    "chol": 185,
    "fbs": 0,
    "restecg": 0,
    "thalach": 175,
    "exang": 0,
    "oldpeak": 0.0,
    "slope": 1,
    "ca": 0,
    "thal": 2,
}


@dataclass(frozen=True)
class FieldSpec:
    """Metadata describing one clinical input field in the diagnosis form."""

    key: str
    label: str
    kind: str  # "int", "float", or "choice"
    default: str
    choices: tuple[tuple[str, int], ...] = ()


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("age", "Usia (tahun)", "int", "67"),
    FieldSpec("sex", "Jenis Kelamin", "choice", "1", (("1 - Pria", 1), ("0 - Wanita", 0))),
    FieldSpec(
        "cp",
        "Tipe Nyeri Dada (cp)",
        "choice",
        "0",
        (
            ("0 - Typical Angina", 0),
            ("1 - Atypical Angina", 1),
            ("2 - Non-anginal Pain", 2),
            ("3 - Asymptomatic", 3),
            ("4 - Lainnya", 4),
        ),
    ),
    FieldSpec("trestbps", "Tekanan Darah (mm Hg)", "float", "160"),
    FieldSpec("chol", "Kolesterol Serum (mg/dl)", "float", "286"),
    FieldSpec("fbs", "Gula Darah Puasa > 120", "choice", "1", (("1 - Ya", 1), ("0 - Tidak", 0))),
    FieldSpec(
        "restecg",
        "EKG Istirahat (restecg)",
        "choice",
        "2",
        (("0 - Normal", 0), ("1 - ST-T Abnormal", 1), ("2 - Hypertrophy", 2)),
    ),
    FieldSpec("thalach", "Detak Jantung Maksimum", "float", "108"),
    FieldSpec("exang", "Angina Olahraga (exang)", "choice", "1", (("1 - Ya", 1), ("0 - Tidak", 0))),
    FieldSpec("oldpeak", "Depresi ST (oldpeak)", "float", "3.5"),
    FieldSpec(
        "slope",
        "Kemiringan ST (slope)",
        "choice",
        "2",
        (("0 - Upsloping", 0), ("1 - Flat", 1), ("2 - Downsloping", 2), ("3 - Lainnya", 3)),
    ),
    FieldSpec("ca", "Pembuluh Tersumbat (ca: 0-4)", "float", "3"),
    FieldSpec("thal", "Thalassemia (thal: 0-7)", "float", "2"),
)


class ApiError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""


class ApiClient:
    """Thin HTTP client for communicating with the FastAPI backend."""

    def __init__(self, base_url: str = DEFAULT_API_URL, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.RequestError as exc:
            raise ApiError(f"Gagal terhubung ke backend ({self.base_url}): {exc}") from exc

        if response.status_code >= 400:
            raise ApiError(self._extract_error_message(response))
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return f"HTTP {response.status_code}: {response.text}"

        detail = payload.get("detail")
        if isinstance(detail, list):
            parts = [
                f"{'.'.join(str(loc) for loc in item.get('loc', []))}: {item.get('msg', '')}"
                for item in detail
            ]
            return "Validasi gagal:\n" + "\n".join(parts)
        if detail:
            return str(detail)
        return f"HTTP {response.status_code}"

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def list_patients(self, search: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": 200}
        if search:
            params["search"] = search
        return self._request("GET", "/api/patients", params=params)

    def create_patient(self, full_name: str, medical_record_no: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {"full_name": full_name}
        if medical_record_no:
            payload["medical_record_no"] = medical_record_no
        return self._request("POST", "/api/patients", json=payload)

    def create_diagnosis(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/diagnoses", json=payload)

    def list_diagnoses(
        self, patient_id: int | None = None, status_filter: str | None = None
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": 200}
        if patient_id is not None:
            params["patient_id"] = patient_id
        if status_filter and status_filter != "Semua":
            params["status"] = status_filter
        return self._request("GET", "/api/diagnoses", params=params)

    def get_diagnosis(self, diagnosis_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/diagnoses/{diagnosis_id}")

    def delete_diagnosis(self, diagnosis_id: int) -> None:
        self._request("DELETE", f"/api/diagnoses/{diagnosis_id}")


def parse_form_inputs(raw_values: dict[str, str]) -> dict[str, int | float]:
    """Convert raw Tkinter string values into typed int/float features for the API."""
    parsed: dict[str, int | float] = {}
    for spec in FIELD_SPECS:
        raw = raw_values[spec.key].strip()
        if not raw:
            raise ValueError(f"Field '{spec.label}' wajib diisi.")
        if spec.kind == "choice":
            # Choice strings follow "<int> - <label>" format.
            token = raw.split(" - ", 1)[0].strip()
            parsed[spec.key] = int(token)
        elif spec.kind == "int":
            parsed[spec.key] = int(raw)
        else:
            parsed[spec.key] = float(raw)
    return parsed


def _draw_rounded_rect(
    canvas: tk.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    radius: float = 16,
    **kwargs: Any,
) -> int:
    """Draw a smooth rounded rectangle polygon on a Tkinter Canvas."""
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = [
        x1 + r, y1,
        x2 - r, y1,
        x2, y1,
        x2, y1 + r,
        x2, y2 - r,
        x2, y2,
        x2 - r, y2,
        x1 + r, y2,
        x1, y2,
        x1, y2 - r,
        x1, y1 + r,
        x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


class RoundedCard(tk.Canvas):
    """Canvas-backed card with rounded corners, soft border, and an inner content Frame."""

    def __init__(
        self,
        parent: tk.Widget,
        bg_card: str = THEME["bg_card"],
        border_color: str = THEME["border"],
        radius: int = 16,
        pad: int = 16,
        **kwargs: Any,
    ) -> None:
        parent_bg = kwargs.pop("bg", None) or parent.cget("bg")
        super().__init__(
            parent,
            bg=parent_bg,
            highlightthickness=0,
            bd=0,
            **kwargs,
        )
        self.bg_card = bg_card
        self.border_color = border_color
        self.radius = radius
        self.pad = pad
        self.body = tk.Frame(self, bg=bg_card)
        self._window_id = self.create_window(pad, pad, window=self.body, anchor="nw")
        self._rect_id: int | None = None
        self.bind("<Configure>", self._on_configure)

    def _on_configure(self, event: tk.Event[Any]) -> None:
        w, h = max(event.width, 40), max(event.height, 40)
        if self._rect_id is not None:
            self.delete(self._rect_id)
        self._rect_id = _draw_rounded_rect(
            self,
            1,
            1,
            w - 2,
            h - 2,
            radius=self.radius,
            fill=self.bg_card,
            outline=self.border_color,
            width=1,
        )
        self.tag_lower(self._rect_id)
        self.coords(self._window_id, self.pad, self.pad)
        self.itemconfigure(
            self._window_id,
            width=max(w - 2 * self.pad, 10),
            height=max(h - 2 * self.pad, 10),
        )


class HeartDiagnosisApp(tk.Tk):
    """Main Tkinter window with Neurone-inspired medical dashboard aesthetic."""

    NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
        ("dashboard", "Dashboard", "⊞"),
        ("analysis", "Analisis Pasien", "🩺"),
        ("history", "Riwayat Analisis", "↺"),
        ("patients", "Data Medis", "▤"),
        ("stats", "Statistik & Laporan", "◔"),
        ("settings", "Pengaturan", "⚙"),
    )

    def __init__(self, api_client: ApiClient | None = None, auto_start_backend: bool = True) -> None:
        super().__init__()
        self.api = api_client or ApiClient()
        self.auto_start_backend = auto_start_backend
        self._backend_process: subprocess.Popen[str] | None = None
        self._backend_server: Any = None
        self._backend_thread: threading.Thread | None = None
        self._backend_log_handle: Any = None
        self._patients_cache: list[dict[str, Any]] = []
        self._diagnoses_cache: list[dict[str, Any]] = []
        self._patient_choice_map: dict[str, int | None] = {"Anonim (Tanpa Pasien)": None}
        self._field_vars: dict[str, tk.StringVar] = {}
        self._active_page = "dashboard"
        self._nav_buttons: dict[str, tuple[tk.Frame, tk.Label, tk.Label]] = {}
        self._pages: dict[str, tk.Frame] = {}
        self._last_health: dict[str, Any] = {}

        self.title("Neurone — Sistem Diagnosa Penyakit Jantung")
        self.geometry("1220x780")
        self.minsize(1040, 680)
        self.configure(bg=THEME["bg_app"])
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._configure_styles()
        self._build_shell()
        self._select_page("dashboard")
        self.after(150, self._bootstrap_backend)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("TFrame", background=THEME["bg_card"])
        style.configure("TLabel", background=THEME["bg_card"], foreground=THEME["text_body"], font=("Segoe UI", 10))
        style.configure("Sub.TLabel", background=THEME["bg_card"], foreground=THEME["text_muted"], font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background=THEME["bg_card"], foreground=THEME["text_dark"], font=("Segoe UI", 11, "bold"))
        style.configure(
            "TCombobox",
            fieldbackground=THEME["bg_input"],
            background=THEME["bg_card"],
            foreground=THEME["text_dark"],
            padding=5,
        )
        style.configure(
            "TEntry",
            fieldbackground=THEME["bg_input"],
            foreground=THEME["text_dark"],
            padding=5,
        )
        style.configure(
            "Neurone.Treeview",
            background=THEME["bg_card"],
            foreground=THEME["text_dark"],
            fieldbackground=THEME["bg_card"],
            rowheight=32,
            borderwidth=0,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Neurone.Treeview.Heading",
            background="#F8FAFC",
            foreground=THEME["text_muted"],
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=(8, 6),
        )
        style.map(
            "Neurone.Treeview",
            background=[("selected", THEME["primary_light"])],
            foreground=[("selected", THEME["primary"])],
        )

    def _build_shell(self) -> None:
        # Left Sidebar
        self.sidebar = tk.Frame(self, bg=THEME["bg_sidebar"], width=224)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        sep = tk.Frame(self, bg=THEME["border"], width=1)
        sep.pack(side=tk.LEFT, fill=tk.Y)

        self._build_sidebar()

        # Right Workspace (Topbar + Page Container)
        self.workspace = tk.Frame(self, bg=THEME["bg_app"])
        self.workspace.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_topbar()

        self.page_container = tk.Frame(self.workspace, bg=THEME["bg_app"])
        self.page_container.pack(fill=tk.BOTH, expand=True, padx=22, pady=(8, 18))

        self._build_dashboard_page()
        self._build_analysis_page()
        self._build_history_page()
        self._build_patients_page()
        self._build_stats_page()
        self._build_settings_page()

    def _build_sidebar(self) -> None:
        # Brand header
        brand = tk.Frame(self.sidebar, bg=THEME["bg_sidebar"], padx=18, pady=20)
        brand.pack(fill=tk.X)

        logo_canvas = tk.Canvas(
            brand, width=32, height=32, bg=THEME["bg_sidebar"], highlightthickness=0
        )
        logo_canvas.pack(side=tk.LEFT)
        _draw_rounded_rect(logo_canvas, 2, 2, 30, 30, radius=8, fill=THEME["primary_light"], outline="")
        logo_canvas.create_line(
            6, 17, 11, 17, 14, 9, 18, 24, 21, 14, 24, 17, 27, 17,
            fill=THEME["primary"], width=2.2, capstyle=tk.ROUND, joinstyle=tk.ROUND,
        )

        tk.Label(
            brand,
            text="Neurone",
            bg=THEME["bg_sidebar"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side=tk.LEFT, padx=(10, 0))

        # Navigation Menu
        nav_frame = tk.Frame(self.sidebar, bg=THEME["bg_sidebar"], padx=12)
        nav_frame.pack(fill=tk.X, pady=(6, 0))

        for key, title, icon in self.NAV_ITEMS:
            row = tk.Frame(nav_frame, bg=THEME["bg_sidebar"], cursor="hand2", padx=12, pady=10)
            row.pack(fill=tk.X, pady=3)

            icon_lbl = tk.Label(
                row, text=icon, bg=THEME["bg_sidebar"], fg=THEME["text_muted"], font=("Segoe UI", 11), width=2
            )
            icon_lbl.pack(side=tk.LEFT)
            text_lbl = tk.Label(
                row, text=title, bg=THEME["bg_sidebar"], fg=THEME["text_body"], font=("Segoe UI", 10, "bold")
            )
            text_lbl.pack(side=tk.LEFT, padx=(8, 0))

            for widget in (row, icon_lbl, text_lbl):
                widget.bind("<Button-1>", lambda _e, k=key: self._select_page(k))

            self._nav_buttons[key] = (row, icon_lbl, text_lbl)

        # Bottom ECG Accent + Tagline
        bottom = tk.Frame(self.sidebar, bg=THEME["bg_sidebar"], pady=18)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        ecg = tk.Canvas(bottom, width=200, height=50, bg=THEME["bg_sidebar"], highlightthickness=0)
        ecg.pack()
        ecg.create_line(
            0, 28, 55, 28, 65, 22, 72, 28, 82, 28, 90, 8, 98, 42, 106, 20, 114, 28,
            135, 28, 144, 22, 152, 28, 200, 28,
            fill="#CFE0FA", width=2, smooth=False,
        )
        tk.Label(
            bottom,
            text="Jaga Jantung,\nJaga Masa Depan",
            bg=THEME["bg_sidebar"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 9),
            justify=tk.CENTER,
        ).pack(pady=(6, 2))
        tk.Label(
            bottom, text="♡", bg=THEME["bg_sidebar"], fg=THEME["text_muted"], font=("Segoe UI", 12)
        ).pack()

    def _build_topbar(self) -> None:
        topbar = tk.Frame(self.workspace, bg=THEME["bg_app"], padx=22, pady=14)
        topbar.pack(fill=tk.X)

        # Left breadcrumb
        left = tk.Frame(topbar, bg=THEME["bg_app"])
        left.pack(side=tk.LEFT)
        tk.Label(left, text="⌂", bg=THEME["bg_app"], fg=THEME["primary"], font=("Segoe UI", 13)).pack(
            side=tk.LEFT
        )
        self.breadcrumb_var = tk.StringVar(value="Dashboard")
        tk.Label(
            left,
            textvariable=self.breadcrumb_var,
            bg=THEME["bg_app"],
            fg=THEME["primary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(6, 0))

        # Center Search Pill
        search_wrap = tk.Canvas(topbar, width=360, height=36, bg=THEME["bg_app"], highlightthickness=0)
        search_wrap.pack(side=tk.LEFT, padx=(48, 0))
        _draw_rounded_rect(
            search_wrap, 1, 1, 358, 34, radius=17, fill=THEME["bg_card"], outline=THEME["border"], width=1
        )
        search_inner = tk.Frame(search_wrap, bg=THEME["bg_card"])
        search_wrap.create_window(14, 18, window=search_inner, anchor="w", width=330)
        tk.Label(search_inner, text="🔍", bg=THEME["bg_card"], fg=THEME["text_muted"], font=("Segoe UI", 9)).pack(
            side=tk.LEFT
        )
        self.global_search_var = tk.StringVar()
        search_entry = tk.Entry(
            search_inner,
            textvariable=self.global_search_var,
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            bd=0,
            font=("Segoe UI", 9),
            insertbackground=THEME["primary"],
        )
        search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        search_entry.insert(0, "Cari data pasien...")
        search_entry.config(fg=THEME["text_muted"])

        def _focus_in(_e: Any) -> None:
            if search_entry.get() == "Cari data pasien...":
                search_entry.delete(0, tk.END)
                search_entry.config(fg=THEME["text_dark"])

        def _focus_out(_e: Any) -> None:
            if not search_entry.get().strip():
                search_entry.insert(0, "Cari data pasien...")
                search_entry.config(fg=THEME["text_muted"])

        search_entry.bind("<FocusIn>", _focus_in)
        search_entry.bind("<FocusOut>", _focus_out)
        search_entry.bind("<Return>", lambda _e: self._run_global_search())

        # Right status & profile
        right = tk.Frame(topbar, bg=THEME["bg_app"])
        right.pack(side=tk.RIGHT)

        self.status_label = tk.Label(
            right,
            text="● Menghubungkan...",
            bg=THEME["warning_bg"],
            fg=THEME["warning_text"],
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
        )
        self.status_label.pack(side=tk.LEFT, padx=(0, 10))

        self.alert_bell_btn = tk.Button(
            right,
            text="🔔 0",
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            activebackground=THEME["primary_light"],
            bd=0,
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
            command=self._open_alert_history,
        )
        self.alert_bell_btn.pack(side=tk.LEFT, padx=(0, 10))

        profile = tk.Label(
            right,
            text="DR  Klinik Jantung",
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
        )
        profile.pack(side=tk.LEFT)

    def _select_page(self, page_key: str) -> None:
        self._active_page = page_key
        title_map = {k: title for k, title, _ in self.NAV_ITEMS}
        self.breadcrumb_var.set(title_map.get(page_key, "Dashboard"))

        for key, (row, icon_lbl, text_lbl) in self._nav_buttons.items():
            if key == page_key:
                row.configure(bg=THEME["primary"])
                icon_lbl.configure(bg=THEME["primary"], fg="#FFFFFF")
                text_lbl.configure(bg=THEME["primary"], fg="#FFFFFF")
            else:
                row.configure(bg=THEME["bg_sidebar"])
                icon_lbl.configure(bg=THEME["bg_sidebar"], fg=THEME["text_muted"])
                text_lbl.configure(bg=THEME["bg_sidebar"], fg=THEME["text_body"])

        for key, frame in self._pages.items():
            if key == page_key:
                frame.pack(fill=tk.BOTH, expand=True)
            else:
                frame.pack_forget()

        if page_key == "stats":
            self._update_stats_page()

    def _run_global_search(self) -> None:
        query = self.global_search_var.get().strip()
        if query == "Cari data pasien...":
            query = ""
        self.patient_search_var.set(query)
        self._select_page("patients")
        self._load_patients()

    def _open_alert_history(self) -> None:
        self.hist_status_var.set("ALERT")
        self._select_page("history")
        self._load_history()

    # ------------------------------------------------------------------ #
    # PAGE 1: DASHBOARD OVERVIEW (Matches Reference Image)
    # ------------------------------------------------------------------ #
    def _build_dashboard_page(self) -> None:
        page = tk.Frame(self.page_container, bg=THEME["bg_app"])
        self._pages["dashboard"] = page

        # Title Row
        title_row = tk.Frame(page, bg=THEME["bg_app"])
        title_row.pack(fill=tk.X, pady=(0, 14))

        left_title = tk.Frame(title_row, bg=THEME["bg_app"])
        left_title.pack(side=tk.LEFT)
        tk.Label(
            left_title,
            text="Overview Kesehatan Jantung",
            bg=THEME["bg_app"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 20, "bold"),
        ).pack(anchor=tk.W)
        tk.Label(
            left_title,
            text="Analisis risiko berbasis machine learning",
            bg=THEME["bg_app"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W)

        right_ctrl = tk.Frame(title_row, bg=THEME["bg_app"])
        right_ctrl.pack(side=tk.RIGHT, anchor=tk.S)
        today_str = datetime.now().strftime("%d %b %Y")
        tk.Button(
            right_ctrl,
            text=f"📅  {today_str}   ↻",
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            activebackground=THEME["primary_light"],
            bd=1,
            relief=tk.SOLID,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
            command=self._refresh_all,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            right_ctrl,
            text="+ Analisis Baru",
            bg=THEME["primary"],
            fg="#FFFFFF",
            activebackground=THEME["primary_hover"],
            activeforeground="#FFFFFF",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=7,
            cursor="hand2",
            command=lambda: self._select_page("analysis"),
        ).pack(side=tk.LEFT)

        # Top 3-Column Row
        top_grid = tk.Frame(page, bg=THEME["bg_app"], height=285)
        top_grid.pack(fill=tk.X, pady=(0, 14))
        top_grid.pack_propagate(False)
        top_grid.columnconfigure(0, weight=5, uniform="top")
        top_grid.columnconfigure(1, weight=4, uniform="top")
        top_grid.columnconfigure(2, weight=4, uniform="top")
        top_grid.rowconfigure(0, weight=1)

        # 1) Left Hero Heart Card
        hero_card = RoundedCard(top_grid, bg_card=THEME["bg_hero"], border_color=THEME["border"], pad=12)
        hero_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.hero_canvas = tk.Canvas(hero_card.body, bg=THEME["bg_hero"], highlightthickness=0)
        self.hero_canvas.pack(fill=tk.BOTH, expand=True)
        self.hero_canvas.bind("<Configure>", lambda _e: self._draw_hero_card())

        # 2) Middle 3 Stacked KPI Cards
        kpi_col = tk.Frame(top_grid, bg=THEME["bg_app"])
        kpi_col.grid(row=0, column=1, sticky="nsew", padx=(0, 12))
        kpi_col.rowconfigure(0, weight=1)
        kpi_col.rowconfigure(1, weight=1)
        kpi_col.rowconfigure(2, weight=1)
        kpi_col.columnconfigure(0, weight=1)

        self.kpi_total_var = tk.StringVar(value="0 Pasien")
        self.kpi_high_var = tk.StringVar(value="0 Pasien")
        self.kpi_low_var = tk.StringVar(value="0 Pasien")

        self._build_kpi_card(kpi_col, 0, "Total Pasien", self.kpi_total_var, "👥", THEME["primary_light"], THEME["primary"])
        self._build_kpi_card(kpi_col, 1, "Risiko Tinggi", self.kpi_high_var, "♥", THEME["danger_bg"], THEME["danger"])
        self._build_kpi_card(kpi_col, 2, "Risiko Rendah", self.kpi_low_var, "🛡", THEME["success_bg"], THEME["success"])

        # 3) Right AI Result Summary Card
        ai_card = RoundedCard(
            top_grid, bg_card=THEME["bg_card_blue"], border_color=THEME["border_blue"], pad=16
        )
        ai_card.grid(row=0, column=2, sticky="nsew")

        ai_header = tk.Frame(ai_card.body, bg=THEME["bg_card_blue"])
        ai_header.pack(fill=tk.X)
        tk.Label(
            ai_header,
            text="📊 Hasil Analisis AI",
            bg=THEME["bg_card_blue"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)
        self.dash_ai_pill = tk.Label(
            ai_header,
            text="● Menunggu",
            bg=THEME["neutral_bg"],
            fg=THEME["text_body"],
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        )
        self.dash_ai_pill.pack(side=tk.RIGHT)

        tk.Label(
            ai_card.body,
            text="Skor Risiko",
            bg=THEME["bg_card_blue"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(pady=(14, 0))

        self.dash_score_var = tk.StringVar(value="-")
        tk.Label(
            ai_card.body,
            textvariable=self.dash_score_var,
            bg=THEME["bg_card_blue"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 34, "bold"),
        ).pack(pady=(0, 6))

        self.dash_progress_canvas = tk.Canvas(
            ai_card.body, height=14, bg=THEME["bg_card_blue"], highlightthickness=0
        )
        self.dash_progress_canvas.pack(fill=tk.X, padx=12, pady=(0, 14))
        self.dash_progress_canvas.bind("<Configure>", lambda _e: self._draw_dash_progress())

        self.dash_status_banner = tk.Label(
            ai_card.body,
            text="Belum ada analisis terbaru",
            bg="#FFFFFF",
            fg=THEME["text_muted"],
            font=("Segoe UI", 10, "bold"),
            pady=10,
        )
        self.dash_status_banner.pack(fill=tk.X, padx=6, pady=(0, 10))

        tk.Label(
            ai_card.body,
            text="Ilustrasi data — bukan diagnosis medis",
            bg=THEME["bg_card_blue"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 8, "italic"),
        ).pack(side=tk.BOTTOM)

        # Bottom 2-Column Row
        bot_grid = tk.Frame(page, bg=THEME["bg_app"])
        bot_grid.pack(fill=tk.BOTH, expand=True)
        bot_grid.columnconfigure(0, weight=8, uniform="bot")
        bot_grid.columnconfigure(1, weight=4, uniform="bot")
        bot_grid.rowconfigure(0, weight=1)

        # Left: Recent History Card
        hist_card = RoundedCard(bot_grid, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=16)
        hist_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        hist_hdr = tk.Frame(hist_card.body, bg=THEME["bg_card"])
        hist_hdr.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            hist_hdr,
            text="↺  Riwayat Analisis",
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)
        tk.Button(
            hist_hdr,
            text="Lihat Semua →",
            bg="#F8FAFC",
            fg=THEME["text_dark"],
            activebackground=THEME["primary_light"],
            bd=1,
            relief=tk.SOLID,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self._select_page("history"),
        ).pack(side=tk.RIGHT)

        self.dash_recent_frame = tk.Frame(hist_card.body, bg=THEME["bg_card"])
        self.dash_recent_frame.pack(fill=tk.BOTH, expand=True)

        # Right: Risk Distribution Donut Card
        dist_card = RoundedCard(bot_grid, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=16)
        dist_card.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            dist_card.body,
            text="📊  Distribusi Risiko",
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor=tk.W, pady=(0, 8))

        self.donut_canvas = tk.Canvas(dist_card.body, bg=THEME["bg_card"], highlightthickness=0)
        self.donut_canvas.pack(fill=tk.BOTH, expand=True)
        self.donut_canvas.bind("<Configure>", lambda _e: self._draw_donut_chart(self.donut_canvas))

        self._latest_risk_pct: float | None = None
        self._latest_status: str | None = None

    def _build_kpi_card(
        self,
        parent: tk.Widget,
        row: int,
        label: str,
        value_var: tk.StringVar,
        icon: str,
        icon_bg: str,
        icon_fg: str,
    ) -> None:
        pady = (0, 8) if row < 2 else (0, 0)
        card = RoundedCard(parent, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=12)
        card.grid(row=row, column=0, sticky="nsew", pady=pady)

        icon_box = tk.Label(
            card.body,
            text=icon,
            bg=icon_bg,
            fg=icon_fg,
            font=("Segoe UI", 14, "bold"),
            width=3,
            pady=6,
        )
        icon_box.pack(side=tk.LEFT, padx=(2, 14))

        txt = tk.Frame(card.body, bg=THEME["bg_card"])
        txt.pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(txt, text=label, bg=THEME["bg_card"], fg=THEME["text_muted"], font=("Segoe UI", 9)).pack(
            anchor=tk.W
        )
        tk.Label(
            txt, textvariable=value_var, bg=THEME["bg_card"], fg=THEME["text_dark"], font=("Segoe UI", 15, "bold")
        ).pack(anchor=tk.W)

    def _draw_hero_card(self) -> None:
        c = self.hero_canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 80 or h < 80:
            return

        # Soft decorative "+" medical marks
        for px, py in ((26, h * 0.45), (w - 28, h * 0.78), (w - 38, 36)):
            c.create_text(px, py, text="+", fill="#DBEAFE", font=("Segoe UI", 22, "bold"))

        # Top-left Neurone pill
        _draw_rounded_rect(c, 4, 4, 108, 30, radius=13, fill="#FFFFFF", outline=THEME["border"])
        c.create_oval(14, 13, 22, 21, fill=THEME["primary"], outline="")
        c.create_text(62, 17, text="Neurone", fill=THEME["text_dark"], font=("Segoe UI", 9, "bold"))

        # Stylized Vector Heart in center-right
        cx, cy = w * 0.56, h * 0.48
        s = min(w, h) * 0.34
        # Vessels / Aorta
        c.create_polygon(
            cx - s * 0.28, cy - s * 0.45,
            cx - s * 0.12, cy - s * 1.05,
            cx + s * 0.14, cy - s * 1.05,
            cx + s * 0.22, cy - s * 0.42,
            fill="#DC2626", outline="#991B1B", width=1, smooth=True,
        )
        c.create_oval(cx - s * 0.45, cy - s * 0.85, cx - s * 0.12, cy - s * 0.30, fill="#B91C1C", outline="")
        # Main Heart body (two lobes + apex)
        c.create_oval(cx - s * 0.85, cy - s * 0.65, cx + s * 0.05, cy + s * 0.25, fill="#EF4444", outline="")
        c.create_oval(cx - s * 0.05, cy - s * 0.65, cx + s * 0.85, cy + s * 0.25, fill="#E11D48", outline="")
        c.create_polygon(
            cx - s * 0.82, cy - s * 0.15,
            cx + s * 0.82, cy - s * 0.15,
            cx + s * 0.05, cy + s * 1.02,
            fill="#DC2626", outline="", smooth=True,
        )
        # Highlight & coronary vessel lines
        c.create_oval(cx - s * 0.55, cy - s * 0.42, cx - s * 0.20, cy - s * 0.10, fill="#FCA5A5", outline="")
        c.create_line(
            cx + s * 0.05, cy - s * 0.35, cx - s * 0.10, cy + s * 0.15, cx - s * 0.25, cy + s * 0.55,
            fill="#991B1B", width=2, smooth=True,
        )
        c.create_line(
            cx - s * 0.06, cy + s * 0.05, cx + s * 0.32, cy + s * 0.35,
            fill="#991B1B", width=1.6, smooth=True,
        )

        # Floating mini Risk Score card at bottom-left
        bx1, by1, bx2, by2 = 4, h - 98, 178, h - 4
        _draw_rounded_rect(c, bx1, by1, bx2, by2, radius=14, fill="#FFFFFF", outline=THEME["border"])
        risk_str = f"{self._latest_risk_pct:.0f}%" if self._latest_risk_pct is not None else "-"
        is_alert = self._latest_status == "ALERT"
        badge_bg = THEME["danger_bg"] if is_alert else THEME["success_bg"]
        badge_fg = THEME["danger"] if is_alert else THEME["success"]
        badge_sym = "▲" if is_alert else "✓"

        _draw_rounded_rect(c, bx1 + 10, by1 + 12, bx1 + 36, by1 + 38, radius=8, fill=badge_bg, outline="")
        c.create_text(bx1 + 23, by1 + 25, text=badge_sym, fill=badge_fg, font=("Segoe UI", 10, "bold"))
        c.create_text(bx1 + 46, by1 + 16, text="Skor Risiko", fill=THEME["text_muted"], font=("Segoe UI", 8), anchor="w")
        c.create_text(bx1 + 46, by1 + 32, text=risk_str, fill=THEME["text_dark"], font=("Segoe UI", 13, "bold"), anchor="w")

        # Mini ECG wave inside floating box
        wave_y = by2 - 20
        c.create_line(
            bx1 + 12, wave_y, bx1 + 36, wave_y, bx1 + 44, wave_y - 12, bx1 + 52, wave_y + 10,
            bx1 + 60, wave_y - 4, bx1 + 88, wave_y, bx1 + 96, wave_y - 14, bx1 + 104, wave_y + 8,
            bx1 + 114, wave_y, bx2 - 12, wave_y,
            fill=badge_fg, width=1.8, smooth=False,
        )

    def _draw_dash_progress(self) -> None:
        c = self.dash_progress_canvas
        c.delete("all")
        w = max(c.winfo_width(), 60)
        _draw_rounded_rect(c, 0, 2, w, 12, radius=5, fill="#DBEAFE", outline="")
        pct = self._latest_risk_pct if self._latest_risk_pct is not None else 0.0
        fill_w = max(10, int(w * max(0.0, min(100.0, pct)) / 100.0)) if pct > 0 else 0
        if fill_w > 0:
            bar_color = THEME["danger"] if self._latest_status == "ALERT" else THEME["primary"]
            _draw_rounded_rect(c, 0, 2, fill_w, 12, radius=5, fill=bar_color, outline="")

    def _draw_donut_chart(self, canvas: tk.Canvas) -> None:
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 80 or h < 80:
            return

        total = len(self._diagnoses_cache)
        high_cnt = sum(1 for r in self._diagnoses_cache if r.get("status") == "ALERT")
        low_cnt = total - high_cnt

        diameter = min(w * 0.44, h * 0.72, 130)
        cx = w * 0.28
        cy = h * 0.50
        x1, y1, x2, y2 = cx - diameter / 2, cy - diameter / 2, cx + diameter / 2, cy + diameter / 2

        if total == 0:
            canvas.create_oval(x1, y1, x2, y2, outline="#E2E8F0", width=20)
            canvas.create_text(cx, cy, text="0", fill=THEME["text_muted"], font=("Segoe UI", 14, "bold"))
            high_pct, low_pct = 0.0, 0.0
        else:
            high_pct = (high_cnt / total) * 100.0
            low_pct = (low_cnt / total) * 100.0
            high_ext = (high_cnt / total) * 360.0
            low_ext = 360.0 - high_ext

            if low_ext > 0:
                canvas.create_arc(
                    x1, y1, x2, y2,
                    start=90 - high_ext, extent=-low_ext if low_ext < 360 else -359.9,
                    style=tk.ARC, outline=THEME["success"], width=22,
                )
            if high_ext > 0:
                canvas.create_arc(
                    x1, y1, x2, y2,
                    start=90, extent=-high_ext if high_ext < 360 else -359.9,
                    style=tk.ARC, outline=THEME["danger"], width=22,
                )

        # Legend on the right
        lx = w * 0.56
        ly1 = cy - 16
        ly2 = cy + 16
        _draw_rounded_rect(canvas, lx, ly1 - 6, lx + 12, ly1 + 6, radius=3, fill=THEME["danger"], outline="")
        canvas.create_text(
            lx + 20, ly1, text=f"Risiko Tinggi ({high_pct:.0f}%)",
            fill=THEME["text_dark"], font=("Segoe UI", 10), anchor="w",
        )
        _draw_rounded_rect(canvas, lx, ly2 - 6, lx + 12, ly2 + 6, radius=3, fill=THEME["success"], outline="")
        canvas.create_text(
            lx + 20, ly2, text=f"Risiko Rendah ({low_pct:.0f}%)",
            fill=THEME["text_dark"], font=("Segoe UI", 10), anchor="w",
        )

    def _render_dashboard_recent(self) -> None:
        for child in self.dash_recent_frame.winfo_children():
            child.destroy()

        # Header row
        hdr = tk.Frame(self.dash_recent_frame, bg=THEME["bg_card"])
        hdr.pack(fill=tk.X, pady=(0, 4))
        for text, width in (("Tanggal", 22), ("Skor Risiko", 12), ("Status", 20), ("Metode Model", 18)):
            tk.Label(
                hdr, text=text, bg=THEME["bg_card"], fg=THEME["text_muted"],
                font=("Segoe UI", 9, "bold"), width=width, anchor="w",
            ).pack(side=tk.LEFT, padx=4)
        tk.Frame(self.dash_recent_frame, bg=THEME["border"], height=1).pack(fill=tk.X, pady=(2, 4))

        recent = self._diagnoses_cache[:4]
        if not recent:
            tk.Label(
                self.dash_recent_frame,
                text="Belum ada riwayat analisis. Mulai di menu 'Analisis Pasien'.",
                bg=THEME["bg_card"],
                fg=THEME["text_muted"],
                font=("Segoe UI", 10),
                pady=28,
            ).pack()
            return

        for rec in recent:
            row = tk.Frame(self.dash_recent_frame, bg=THEME["bg_card"], cursor="hand2", pady=7)
            row.pack(fill=tk.X)
            row.bind("<Button-1>", lambda _e, r=rec: self._select_dashboard_record(r))

            dt_text = f"📅  {rec['created_at'][:16].replace('T', ', ')}"
            tk.Label(
                row, text=dt_text, bg=THEME["bg_card"], fg=THEME["text_body"],
                font=("Segoe UI", 9), width=22, anchor="w",
            ).pack(side=tk.LEFT, padx=4)

            tk.Label(
                row, text=f"{rec['risk_percentage']:.0f}%", bg=THEME["bg_card"], fg=THEME["text_dark"],
                font=("Segoe UI", 10, "bold"), width=12, anchor="w",
            ).pack(side=tk.LEFT, padx=4)

            is_alert = rec["status"] == "ALERT"
            pill_bg = THEME["danger_bg"] if is_alert else THEME["success_bg"]
            pill_fg = THEME["danger_text"] if is_alert else THEME["success_text"]
            pill_txt = "▲ Perlu Pemeriksaan" if is_alert else "✓ Kondisi Stabil"
            pill_wrap = tk.Frame(row, bg=THEME["bg_card"], width=155)
            pill_wrap.pack(side=tk.LEFT, padx=4)
            pill_wrap.pack_propagate(False)
            tk.Label(
                pill_wrap, text=pill_txt, bg=pill_bg, fg=pill_fg,
                font=("Segoe UI", 8, "bold"), padx=8, pady=2,
            ).pack(anchor="w")

            tk.Label(
                row, text=rec.get("model_name", "Random Forest"), bg=THEME["bg_card"],
                fg=THEME["text_body"], font=("Segoe UI", 9), width=18, anchor="w",
            ).pack(side=tk.LEFT, padx=4)

            tk.Frame(self.dash_recent_frame, bg="#F1F5F9", height=1).pack(fill=tk.X)

    def _select_dashboard_record(self, rec: dict[str, Any]) -> None:
        self._update_dashboard_ai_card(rec)
        self._draw_hero_card()

    def _update_dashboard_ai_card(self, rec: dict[str, Any] | None) -> None:
        if rec is None:
            self._latest_risk_pct = None
            self._latest_status = None
            self.dash_score_var.set("-")
            self.dash_ai_pill.config(text="● Menunggu", bg=THEME["neutral_bg"], fg=THEME["text_body"])
            self.dash_status_banner.config(
                text="Belum ada analisis terbaru", bg="#FFFFFF", fg=THEME["text_muted"]
            )
        else:
            pct = float(rec["risk_percentage"])
            status_val = rec["status"]
            self._latest_risk_pct = pct
            self._latest_status = status_val
            self.dash_score_var.set(f"{pct:.0f}%")
            self.dash_ai_pill.config(text="● Analisis Selesai", bg=THEME["success_bg"], fg=THEME["success_text"])
            if status_val == "ALERT":
                self.dash_status_banner.config(
                    text="▲  Perlu Pemeriksaan Lanjutan", bg=THEME["danger_bg"], fg=THEME["danger_text"]
                )
            else:
                self.dash_status_banner.config(
                    text="✓  Kondisi Jantung Stabil", bg=THEME["success_bg"], fg=THEME["success_text"]
                )
        self._draw_dash_progress()
        self._draw_hero_card()

    def _refresh_dashboard_metrics(self) -> None:
        total_patients = len(self._patients_cache)
        high_cnt = sum(1 for r in self._diagnoses_cache if r.get("status") == "ALERT")
        low_cnt = sum(1 for r in self._diagnoses_cache if r.get("status") != "ALERT")

        self.kpi_total_var.set(f"{total_patients:,} Pasien".replace(",", "."))
        self.kpi_high_var.set(f"{high_cnt:,} Kasus".replace(",", "."))
        self.kpi_low_var.set(f"{low_cnt:,} Kasus".replace(",", "."))
        self.alert_bell_btn.config(text=f"🔔 {high_cnt}")

        latest = self._diagnoses_cache[0] if self._diagnoses_cache else None
        self._update_dashboard_ai_card(latest)
        self._render_dashboard_recent()
        self._draw_donut_chart(self.donut_canvas)

    # ------------------------------------------------------------------ #
    # PAGE 2: ANALISIS PASIEN (13 Clinical Parameters + AI Result)
    # ------------------------------------------------------------------ #
    def _build_analysis_page(self) -> None:
        page = tk.Frame(self.page_container, bg=THEME["bg_app"])
        self._pages["analysis"] = page

        hdr = tk.Frame(page, bg=THEME["bg_app"])
        hdr.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            hdr, text="Analisis Pasien", bg=THEME["bg_app"], fg=THEME["text_dark"], font=("Segoe UI", 18, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            hdr,
            text="Input 13 parameter klinis pasien untuk memprediksi risiko penyakit jantung",
            bg=THEME["bg_app"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W)

        # Patient & Sample Bar
        top_card = RoundedCard(page, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=12, height=62)
        top_card.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            top_card.body, text="Pasien:", bg=THEME["bg_card"], fg=THEME["text_dark"], font=("Segoe UI", 10, "bold")
        ).pack(side=tk.LEFT)
        self.diag_patient_var = tk.StringVar(value="Anonim (Tanpa Pasien)")
        self.diag_patient_combo = ttk.Combobox(
            top_card.body,
            textvariable=self.diag_patient_var,
            state="readonly",
            width=36,
            values=["Anonim (Tanpa Pasien)"],
        )
        self.diag_patient_combo.pack(side=tk.LEFT, padx=(8, 16))

        tk.Button(
            top_card.body,
            text="Isi Contoh Risiko Tinggi",
            bg=THEME["danger_bg"],
            fg=THEME["danger_text"],
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
            command=lambda: self._fill_sample(HIGH_RISK_SAMPLE),
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            top_card.body,
            text="Isi Contoh Risiko Rendah",
            bg=THEME["success_bg"],
            fg=THEME["success_text"],
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
            command=lambda: self._fill_sample(LOW_RISK_SAMPLE),
        ).pack(side=tk.LEFT)

        body = tk.Frame(page, bg=THEME["bg_app"])
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Left Form Card
        form_card = RoundedCard(body, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=16)
        form_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        form_card.body.columnconfigure(1, weight=1)
        form_card.body.columnconfigure(3, weight=1)

        tk.Label(
            form_card.body,
            text="Parameter Medis (13 Fitur Klinis)",
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 11, "bold"),
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))

        for idx, spec in enumerate(FIELD_SPECS):
            row = (idx // 2) + 1
            col_offset = (idx % 2) * 2
            tk.Label(
                form_card.body, text=spec.label, bg=THEME["bg_card"], fg=THEME["text_body"], font=("Segoe UI", 9)
            ).grid(row=row, column=col_offset, sticky="w", padx=(0, 8), pady=6)

            var = tk.StringVar()
            self._field_vars[spec.key] = var
            if spec.kind == "choice":
                values = [label for label, _ in spec.choices]
                widget = ttk.Combobox(
                    form_card.body, textvariable=var, values=values, state="readonly", width=20
                )
                default_label = next(
                    (label for label, val in spec.choices if str(val) == spec.default),
                    values[0],
                )
                var.set(default_label)
            else:
                var.set(spec.default)
                widget = ttk.Entry(form_card.body, textvariable=var, width=22)
            widget.grid(row=row, column=col_offset + 1, sticky="ew", padx=(0, 14), pady=6)

        self.predict_btn = tk.Button(
            form_card.body,
            text="Analisis Risiko & Simpan ke Database",
            bg=THEME["primary"],
            fg="#FFFFFF",
            activebackground=THEME["primary_hover"],
            activeforeground="#FFFFFF",
            bd=0,
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=10,
            cursor="hand2",
            command=self._submit_diagnosis,
        )
        self.predict_btn.grid(row=8, column=0, columnspan=4, sticky="w", pady=(16, 0))

        # Right Result Card
        res_card = RoundedCard(body, bg_card=THEME["bg_card_blue"], border_color=THEME["border_blue"], pad=18)
        res_card.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            res_card.body,
            text="📊 Hasil Diagnosa AI",
            bg=THEME["bg_card_blue"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor=tk.W, pady=(0, 12))

        self.result_badge = tk.Label(
            res_card.body,
            text="MENUNGGU ANALISIS",
            bg=THEME["neutral_bg"],
            fg=THEME["text_body"],
            font=("Segoe UI", 11, "bold"),
            pady=10,
        )
        self.result_badge.pack(fill=tk.X, pady=(0, 14))

        self.result_score_var = tk.StringVar(value="Skor Risiko: -")
        self.result_threshold_var = tk.StringVar(value="Ambang Batas: 40.00%")
        self.result_meta_var = tk.StringVar(value="ID Rekam: -")

        tk.Label(
            res_card.body,
            textvariable=self.result_score_var,
            bg=THEME["bg_card_blue"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 16, "bold"),
        ).pack(anchor=tk.W, pady=(0, 4))
        tk.Label(
            res_card.body,
            textvariable=self.result_threshold_var,
            bg=THEME["bg_card_blue"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(0, 2))
        tk.Label(
            res_card.body,
            textvariable=self.result_meta_var,
            bg=THEME["bg_card_blue"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 9),
        ).pack(anchor=tk.W, pady=(0, 14))

        tk.Label(
            res_card.body,
            text="Rekomendasi Klinis:",
            bg=THEME["bg_card_blue"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor=tk.W, pady=(0, 6))

        self.result_rec_text = tk.Text(
            res_card.body,
            height=7,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            bg="#FFFFFF",
            fg=THEME["text_body"],
            bd=1,
            relief=tk.SOLID,
            padx=10,
            pady=8,
            state=tk.DISABLED,
        )
        self.result_rec_text.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------ #
    # PAGE 3: RIWAYAT ANALISIS
    # ------------------------------------------------------------------ #
    def _build_history_page(self) -> None:
        page = tk.Frame(self.page_container, bg=THEME["bg_app"])
        self._pages["history"] = page

        hdr = tk.Frame(page, bg=THEME["bg_app"])
        hdr.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            hdr, text="Riwayat Analisis", bg=THEME["bg_app"], fg=THEME["text_dark"], font=("Segoe UI", 18, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            hdr,
            text="Daftar hasil diagnosa risiko jantung yang tersimpan di database",
            bg=THEME["bg_app"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W)

        card = RoundedCard(page, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=16)
        card.pack(fill=tk.BOTH, expand=True)

        filter_bar = tk.Frame(card.body, bg=THEME["bg_card"])
        filter_bar.pack(fill=tk.X, pady=(0, 12))

        tk.Label(filter_bar, text="Filter Status:", bg=THEME["bg_card"], fg=THEME["text_dark"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.hist_status_var = tk.StringVar(value="Semua")
        ttk.Combobox(
            filter_bar,
            textvariable=self.hist_status_var,
            state="readonly",
            width=12,
            values=["Semua", "ALERT", "SAFE"],
        ).pack(side=tk.LEFT, padx=(8, 12))

        for label, bg_c, fg_c, cmd in (
            ("Muat Ulang", THEME["primary_light"], THEME["primary"], self._load_history),
            ("Lihat Detail", "#F1F5F9", THEME["text_dark"], self._view_selected_history),
            ("Hapus Terpilih", THEME["danger_bg"], THEME["danger_text"], self._delete_selected_history),
        ):
            tk.Button(
                filter_bar, text=label, bg=bg_c, fg=fg_c, bd=0,
                font=("Segoe UI", 9, "bold"), padx=12, pady=6, cursor="hand2", command=cmd,
            ).pack(side=tk.LEFT, padx=(0, 8))

        columns = ("id", "patient", "age", "trestbps", "chol", "risk", "status", "created_at")
        tree_frame = tk.Frame(card.body, bg=THEME["bg_card"])
        tree_frame.pack(fill=tk.BOTH, expand=True)

        self.history_tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings", height=14, style="Neurone.Treeview"
        )
        headings = {
            "id": ("ID", 55),
            "patient": ("Pasien", 180),
            "age": ("Usia", 60),
            "trestbps": ("TD (mmHg)", 90),
            "chol": ("Kolesterol", 90),
            "risk": ("Risiko (%)", 90),
            "status": ("Status", 90),
            "created_at": ("Waktu (UTC)", 180),
        }
        for col, (title, width) in headings.items():
            self.history_tree.heading(col, text=title)
            self.history_tree.column(col, width=width, anchor=tk.CENTER if col != "patient" else tk.W)

        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)
        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.history_tree.bind("<Double-1>", lambda _event: self._view_selected_history())

        self.history_detail_var = tk.StringVar(
            value="Klik dua kali baris riwayat untuk melihat detail 13 fitur & rekomendasi."
        )
        tk.Label(
            card.body,
            textvariable=self.history_detail_var,
            bg="#F8FAFC",
            fg=THEME["text_body"],
            font=("Segoe UI", 9),
            wraplength=920,
            justify=tk.LEFT,
            padx=12,
            pady=10,
        ).pack(fill=tk.X, pady=(10, 0))

    # ------------------------------------------------------------------ #
    # PAGE 4: DATA MEDIS (Pasien)
    # ------------------------------------------------------------------ #
    def _build_patients_page(self) -> None:
        page = tk.Frame(self.page_container, bg=THEME["bg_app"])
        self._pages["patients"] = page

        hdr = tk.Frame(page, bg=THEME["bg_app"])
        hdr.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            hdr, text="Data Medis & Pasien", bg=THEME["bg_app"], fg=THEME["text_dark"], font=("Segoe UI", 18, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            hdr,
            text="Registrasi pasien baru dan kelola direktori rekam medis",
            bg=THEME["bg_app"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W)

        reg_card = RoundedCard(page, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=14, height=96)
        reg_card.pack(fill=tk.X, pady=(0, 12))

        tk.Label(
            reg_card.body, text="Daftarkan Pasien Baru", bg=THEME["bg_card"], fg=THEME["text_dark"], font=("Segoe UI", 10, "bold")
        ).pack(anchor=tk.W, pady=(0, 8))

        reg_row = tk.Frame(reg_card.body, bg=THEME["bg_card"])
        reg_row.pack(fill=tk.X)

        tk.Label(reg_row, text="Nama Lengkap:", bg=THEME["bg_card"], fg=THEME["text_body"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.patient_name_var = tk.StringVar()
        ttk.Entry(reg_row, textvariable=self.patient_name_var, width=28).pack(side=tk.LEFT, padx=(6, 14))

        tk.Label(reg_row, text="No. Rekam Medis (Opsional):", bg=THEME["bg_card"], fg=THEME["text_body"], font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.patient_mrn_var = tk.StringVar()
        ttk.Entry(reg_row, textvariable=self.patient_mrn_var, width=20).pack(side=tk.LEFT, padx=(6, 14))

        tk.Button(
            reg_row,
            text="Simpan Pasien",
            bg=THEME["primary"],
            fg="#FFFFFF",
            activebackground=THEME["primary_hover"],
            activeforeground="#FFFFFF",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
            command=self._create_patient,
        ).pack(side=tk.LEFT)

        list_card = RoundedCard(page, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=16)
        list_card.pack(fill=tk.BOTH, expand=True)

        search_bar = tk.Frame(list_card.body, bg=THEME["bg_card"])
        search_bar.pack(fill=tk.X, pady=(0, 10))
        tk.Label(search_bar, text="Cari Pasien:", bg=THEME["bg_card"], fg=THEME["text_dark"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.patient_search_var = tk.StringVar()
        search_inp = ttk.Entry(search_bar, textvariable=self.patient_search_var, width=30)
        search_inp.pack(side=tk.LEFT, padx=(8, 8))
        search_inp.bind("<Return>", lambda _e: self._load_patients())
        tk.Button(
            search_bar,
            text="Cari / Muat Ulang",
            bg=THEME["primary_light"],
            fg=THEME["primary"],
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
            command=self._load_patients,
        ).pack(side=tk.LEFT)

        columns = ("id", "full_name", "medical_record_no", "created_at")
        tree_frame = tk.Frame(list_card.body, bg=THEME["bg_card"])
        tree_frame.pack(fill=tk.BOTH, expand=True)

        self.patients_tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings", height=14, style="Neurone.Treeview"
        )
        for col, title, width in (
            ("id", "ID", 60),
            ("full_name", "Nama Lengkap", 320),
            ("medical_record_no", "No. Rekam Medis", 180),
            ("created_at", "Terdaftar (UTC)", 220),
        ):
            self.patients_tree.heading(col, text=title)
            self.patients_tree.column(col, width=width, anchor=tk.W if col == "full_name" else tk.CENTER)

        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.patients_tree.yview)
        self.patients_tree.configure(yscrollcommand=scrollbar.set)
        self.patients_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # ------------------------------------------------------------------ #
    # PAGE 5: STATISTIK & LAPORAN
    # ------------------------------------------------------------------ #
    def _build_stats_page(self) -> None:
        page = tk.Frame(self.page_container, bg=THEME["bg_app"])
        self._pages["stats"] = page

        hdr = tk.Frame(page, bg=THEME["bg_app"])
        hdr.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            hdr, text="Statistik & Laporan", bg=THEME["bg_app"], fg=THEME["text_dark"], font=("Segoe UI", 18, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            hdr,
            text="Ringkasan agregat hasil skrining risiko jantung dari database",
            bg=THEME["bg_app"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W)

        card = RoundedCard(page, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=20)
        card.pack(fill=tk.BOTH, expand=True)

        self.stats_summary_var = tk.StringVar(value="Memuat statistik...")
        tk.Label(
            card.body,
            textvariable=self.stats_summary_var,
            bg=THEME["bg_card"],
            fg=THEME["text_dark"],
            font=("Segoe UI", 11),
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 16))

        self.stats_donut_canvas = tk.Canvas(card.body, bg=THEME["bg_card"], highlightthickness=0, height=240)
        self.stats_donut_canvas.pack(fill=tk.BOTH, expand=True)
        self.stats_donut_canvas.bind("<Configure>", lambda _e: self._draw_donut_chart(self.stats_donut_canvas))

    def _update_stats_page(self) -> None:
        total = len(self._diagnoses_cache)
        alerts = sum(1 for r in self._diagnoses_cache if r.get("status") == "ALERT")
        safe = total - alerts
        avg_risk = (
            sum(float(r.get("risk_percentage", 0.0)) for r in self._diagnoses_cache) / total
            if total
            else 0.0
        )
        self.stats_summary_var.set(
            f"Total Pasien Terdaftar: {len(self._patients_cache)}   |   "
            f"Total Analisis: {total}   |   "
            f"Risiko Tinggi (ALERT): {alerts}   |   "
            f"Risiko Rendah (SAFE): {safe}   |   "
            f"Rata-rata Skor Risiko: {avg_risk:.2f}%"
        )
        self._draw_donut_chart(self.stats_donut_canvas)

    # ------------------------------------------------------------------ #
    # PAGE 6: PENGATURAN
    # ------------------------------------------------------------------ #
    def _build_settings_page(self) -> None:
        page = tk.Frame(self.page_container, bg=THEME["bg_app"])
        self._pages["settings"] = page

        hdr = tk.Frame(page, bg=THEME["bg_app"])
        hdr.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            hdr, text="Pengaturan Sistem", bg=THEME["bg_app"], fg=THEME["text_dark"], font=("Segoe UI", 18, "bold")
        ).pack(anchor=tk.W)
        tk.Label(
            hdr,
            text="Informasi koneksi Backend FastAPI, Model Machine Learning, dan Diagnostik",
            bg=THEME["bg_app"],
            fg=THEME["text_muted"],
            font=("Segoe UI", 10),
        ).pack(anchor=tk.W)

        card = RoundedCard(page, bg_card=THEME["bg_card"], border_color=THEME["border"], pad=20)
        card.pack(fill=tk.X)

        self.settings_info_var = tk.StringVar(
            value=f"Backend API URL: {self.api.base_url}\nStatus Model: Memeriksa..."
        )
        tk.Label(
            card.body,
            textvariable=self.settings_info_var,
            bg=THEME["bg_card"],
            fg=THEME["text_body"],
            font=("Segoe UI", 10),
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 14))

        tk.Button(
            card.body,
            text="Cek Koneksi & Muat Ulang Data",
            bg=THEME["primary"],
            fg="#FFFFFF",
            activebackground=THEME["primary_hover"],
            activeforeground="#FFFFFF",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=8,
            cursor="hand2",
            command=self._refresh_all,
        ).pack(anchor=tk.W)

    # ------------------------------------------------------------------ #
    # ASYNC & API HANDLERS (Preserved Feature Set)
    # ------------------------------------------------------------------ #
    def _run_async(
        self,
        worker: Callable[[], Any],
        on_success: Callable[[Any], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        def _target() -> None:
            try:
                result = worker()
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: on_error(exc) if on_error else self._show_error(exc))
            else:
                self.after(0, lambda: on_success(result))

        threading.Thread(target=_target, daemon=True).start()

    def _bootstrap_backend(self) -> None:
        def _ensure_backend() -> dict[str, Any]:
            try:
                return self.api.health()
            except ApiError:
                if not self.auto_start_backend:
                    raise

            if IS_FROZEN:
                import uvicorn
                from main import app as fastapi_app

                config = uvicorn.Config(
                    fastapi_app,
                    host="127.0.0.1",
                    port=8000,
                    log_level="warning",
                    log_config=None,
                )
                server = uvicorn.Server(config)
                server.install_signal_handlers = lambda: None
                self._backend_server = server
                self._backend_thread = threading.Thread(target=server.run, daemon=True)
                self._backend_thread.start()
            else:
                # Always start the FastAPI backend with the current Python
                # interpreter (plain Python, no packaged executable).
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._backend_log_handle = open(
                    PROJECT_DIR / "backend.log", "w", encoding="utf-8"
                )
                self._backend_process = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000"],
                    cwd=str(PROJECT_DIR),
                    stdout=self._backend_log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                    creationflags=creationflags,
                )
            for _ in range(90):
                try:
                    return self.api.health()
                except ApiError:
                    time.sleep(0.5)
            raise ApiError("Backend gagal merespons setelah dijalankan otomatis.")

        def _on_ready(health: dict[str, Any]) -> None:
            self._update_status_badge(health)
            self._load_patients()
            self._load_history()

        def _on_fail(exc: Exception) -> None:
            self.status_label.config(text="● Backend Terputus", bg=THEME["danger_bg"], fg=THEME["danger_text"])
            self._show_error(exc)

        self._run_async(_ensure_backend, _on_ready, _on_fail)

    def _refresh_all(self) -> None:
        self._run_async(
            self.api.health,
            lambda h: (self._update_status_badge(h), self._load_patients(), self._load_history()),
            lambda exc: (
                self.status_label.config(text="● Backend Terputus", bg=THEME["danger_bg"], fg=THEME["danger_text"]),
                self._show_error(exc),
            ),
        )

    def _update_status_badge(self, health: dict[str, Any]) -> None:
        self._last_health = health
        if health.get("model_loaded"):
            model_name = health.get("model_name") or "Model"
            threshold_pct = float(health.get("threshold", 0.4)) * 100
            self.status_label.config(
                text=f"● Terhubung | Cutoff {threshold_pct:.0f}%",
                bg=THEME["success_bg"],
                fg=THEME["success_text"],
            )
            self.settings_info_var.set(
                f"Backend API URL: {self.api.base_url}\n"
                f"Status: Terhubung\n"
                f"Model Aktif: {model_name}\n"
                f"Ambang Batas Alert (Cutoff): {threshold_pct:.2f}%"
            )
        else:
            self.status_label.config(text="● Backend Degraded", bg=THEME["warning_bg"], fg=THEME["warning_text"])

    def _fill_sample(self, sample: dict[str, int | float]) -> None:
        for spec in FIELD_SPECS:
            val = sample[spec.key]
            if spec.kind == "choice":
                label = next(
                    (lbl for lbl, code in spec.choices if code == int(val)),
                    spec.choices[0][0],
                )
                self._field_vars[spec.key].set(label)
            else:
                self._field_vars[spec.key].set(str(val))

    def _submit_diagnosis(self) -> None:
        try:
            raw_values = {key: var.get() for key, var in self._field_vars.items()}
            features = parse_form_inputs(raw_values)
        except ValueError as exc:
            messagebox.showwarning("Input Tidak Valid", str(exc))
            return

        patient_id = self._patient_choice_map.get(self.diag_patient_var.get())
        payload: dict[str, Any] = dict(features)
        if patient_id is not None:
            payload["patient_id"] = patient_id

        self.predict_btn.config(state=tk.DISABLED)

        def _done(record: dict[str, Any]) -> None:
            self.predict_btn.config(state=tk.NORMAL)
            self._render_diagnosis_result(record)
            self._load_history()

        def _err(exc: Exception) -> None:
            self.predict_btn.config(state=tk.NORMAL)
            self._show_error(exc)

        self._run_async(lambda: self.api.create_diagnosis(payload), _done, _err)

    def _render_diagnosis_result(self, record: dict[str, Any]) -> None:
        status_val = record["status"]
        if status_val == "ALERT":
            self.result_badge.config(
                text="▲ [ALERT] TERINDIKASI RISIKO JANTUNG",
                bg=THEME["danger_bg"],
                fg=THEME["danger_text"],
            )
        else:
            self.result_badge.config(
                text="✓ [SAFE] KONDISI JANTUNG STABIL",
                bg=THEME["success_bg"],
                fg=THEME["success_text"],
            )

        self.result_score_var.set(f"Skor Risiko: {record['risk_percentage']:.2f}%")
        self.result_threshold_var.set(
            f"Ambang Batas Alert: {float(record['threshold_used']) * 100:.2f}%"
        )
        self.result_meta_var.set(
            f"ID Rekam DB: #{record['id']} | Model: {record['model_name']}"
        )

        self.result_rec_text.config(state=tk.NORMAL)
        self.result_rec_text.delete("1.0", tk.END)
        self.result_rec_text.insert(tk.END, record["recommendation"])
        self.result_rec_text.config(state=tk.DISABLED)

    def _load_patients(self) -> None:
        search = self.patient_search_var.get().strip() or None
        self._run_async(lambda: self.api.list_patients(search=search), self._on_patients_loaded)

    def _on_patients_loaded(self, patients: list[dict[str, Any]]) -> None:
        self._patients_cache = patients
        for item in self.patients_tree.get_children():
            self.patients_tree.delete(item)

        choice_map: dict[str, int | None] = {"Anonim (Tanpa Pasien)": None}
        for patient in patients:
            mrn = patient.get("medical_record_no") or "-"
            self.patients_tree.insert(
                "",
                tk.END,
                values=(patient["id"], patient["full_name"], mrn, patient["created_at"][:19]),
            )
            label = f"#{patient['id']} - {patient['full_name']} ({mrn})"
            choice_map[label] = patient["id"]

        self._patient_choice_map = choice_map
        self.diag_patient_combo["values"] = list(choice_map.keys())
        if self.diag_patient_var.get() not in choice_map:
            self.diag_patient_var.set("Anonim (Tanpa Pasien)")

        self._refresh_dashboard_metrics()

    def _create_patient(self) -> None:
        full_name = self.patient_name_var.get().strip()
        mrn = self.patient_mrn_var.get().strip() or None
        if not full_name:
            messagebox.showwarning("Input Tidak Valid", "Nama lengkap pasien wajib diisi.")
            return

        def _done(patient: dict[str, Any]) -> None:
            self.patient_name_var.set("")
            self.patient_mrn_var.set("")
            self._load_patients()
            messagebox.showinfo(
                "Berhasil", f"Pasien '{patient['full_name']}' tersimpan dengan ID #{patient['id']}."
            )

        self._run_async(lambda: self.api.create_patient(full_name, mrn), _done)

    def _load_history(self) -> None:
        status_filter = self.hist_status_var.get()
        self._run_async(
            lambda: self.api.list_diagnoses(status_filter=status_filter),
            self._on_history_loaded,
        )

    def _on_history_loaded(self, records: list[dict[str, Any]]) -> None:
        self._diagnoses_cache = records
        patient_names = {p["id"]: p["full_name"] for p in self._patients_cache}
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        for rec in records:
            pid = rec.get("patient_id")
            patient_label = patient_names.get(pid, f"Pasien #{pid}") if pid else "Anonim"
            self.history_tree.insert(
                "",
                tk.END,
                iid=str(rec["id"]),
                values=(
                    rec["id"],
                    patient_label,
                    rec["age"],
                    rec["trestbps"],
                    rec["chol"],
                    f"{rec['risk_percentage']:.2f}%",
                    rec["status"],
                    rec["created_at"][:19],
                ),
            )

        self._refresh_dashboard_metrics()
        if self._active_page == "stats":
            self._update_stats_page()

    def _view_selected_history(self) -> None:
        selected = self.history_tree.selection()
        if not selected:
            messagebox.showinfo("Info", "Pilih salah satu baris riwayat terlebih dahulu.")
            return
        diagnosis_id = int(selected[0])

        def _done(rec: dict[str, Any]) -> None:
            self.history_detail_var.set(
                f"Detail #{rec['id']} [{rec['status']} - {rec['risk_percentage']:.2f}%]: "
                f"age={rec['age']}, sex={rec['sex']}, cp={rec['cp']}, trestbps={rec['trestbps']}, "
                f"chol={rec['chol']}, fbs={rec['fbs']}, restecg={rec['restecg']}, "
                f"thalach={rec['thalach']}, exang={rec['exang']}, oldpeak={rec['oldpeak']}, "
                f"slope={rec['slope']}, ca={rec['ca']}, thal={rec['thal']} | "
                f"Rekomendasi: {rec['recommendation']}"
            )

        self._run_async(lambda: self.api.get_diagnosis(diagnosis_id), _done)

    def _delete_selected_history(self) -> None:
        selected = self.history_tree.selection()
        if not selected:
            messagebox.showinfo("Info", "Pilih baris riwayat yang ingin dihapus.")
            return
        diagnosis_id = int(selected[0])
        if not messagebox.askyesno("Konfirmasi Hapus", f"Hapus riwayat diagnosa #{diagnosis_id}?"):
            return

        def _done(_: Any) -> None:
            self.history_detail_var.set(f"Riwayat #{diagnosis_id} telah dihapus.")
            self._load_history()

        self._run_async(lambda: self.api.delete_diagnosis(diagnosis_id), _done)

    def _show_error(self, exc: Exception) -> None:
        messagebox.showerror("Error", str(exc))

    def _on_close(self) -> None:
        if self._backend_server is not None:
            self._backend_server.should_exit = True
        if self._backend_process is not None and self._backend_process.poll() is None:
            self._backend_process.terminate()
            try:
                self._backend_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._backend_process.kill()
        if self._backend_log_handle is not None:
            self._backend_log_handle.close()
        self.destroy()


def main() -> None:
    """Launch the Tkinter Heart Disease Diagnosis desktop application."""
    app = HeartDiagnosisApp()
    app.mainloop()


if __name__ == "__main__":
    main()
