//! GTK4 / Cairo front end.
//!
//! The Qt UI in `mandel` is replaced by a `gtk4::ApplicationWindow` holding a
//! `DrawingArea`. The fractal image arrives from a worker thread as BGRA bytes
//! and is wrapped in a Cairo image surface; the HUD is drawn directly with
//! Cairo text instead of a Qt overlay texture.
//!
//! Controls mirror the original:
//!   left drag   pan the primary parameter
//!   right drag  pan the secondary parameter
//!   middle+wheel / X1 / X2  change the iteration budget
//!   wheel       zoom
//!   Q F D H M J B A L R F11  same shortcuts as the Qt build
//!   + - (also keypad)         adjust the orbit-quality multiplier

use crate::backend::{self, BackendProbe, ComputeApi, Event, Worker};
use crate::fractal::{samples_for, Complex, Job, Precision, SetKind};
use gtk4::cairo;
use gtk4::gdk;
use gtk4::glib;
use gtk4::prelude::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

const MAX_ITER_CAP: u32 = 1_000_000;

struct AppState {
    set: SetKind,
    precision: Precision,
    z0: Complex,
    c0: Complex,
    zoom: f64,
    max_zoom: f64,
    max_iter: u32,
    iter_done: u32,
    iter_per_frame: u32,
    /// Multiplier on the dynamic orbit budget (Buddhabrot sets).
    quality: f64,
    show_hud: bool,
    fullscreen: bool,
    width: u32,
    height: u32,
    generation: u64,
    /// A job is in flight in the worker.
    pending: bool,
    /// The window is still being resized; wait for it to settle.
    resizing: bool,
    last_resize: Instant,
    frame_time_ms: f64,
    surface: Option<cairo::ImageSurface>,
    drag_primary: bool,
    drag_secondary: bool,
    changing_iter: bool,
    drag_last: (f64, f64),
    probe: BackendProbe,
    active_api: ComputeApi,
    backend_name: String,
    double_supported: bool,
    /// A backend switch is being initialized by the worker.
    switching: bool,
    backend_error: Option<String>,
}

fn backend_display_name(probe: &BackendProbe, api: ComputeApi) -> String {
    match api {
        ComputeApi::Cpu => {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            format!("CPU / rayon ({threads} threads)")
        }
        ComputeApi::Cuda => "CUDA".to_string(),
        ComputeApi::Vulkan => probe
            .vulkan_device
            .as_ref()
            .map(|device| format!("Vulkan / {device}"))
            .unwrap_or_else(|| "Vulkan".to_string()),
    }
}

impl AppState {
    fn new(probe: BackendProbe, initial: ComputeApi) -> Self {
        let double_supported = probe.double_supported(initial);
        Self {
            set: SetKind::Mandelbrot,
            // Float is the default; Double remains selectable when the
            // backend supports FP64 (the toggle is disabled otherwise).
            precision: Precision::Float,
            z0: (0.0, 0.0),
            c0: (0.0, 0.0),
            zoom: 5.0,
            max_zoom: 5.0,
            max_iter: 32,
            iter_done: 0,
            iter_per_frame: 32,
            quality: 1.0,
            show_hud: true,
            fullscreen: false,
            width: 0,
            height: 0,
            generation: 0,
            pending: false,
            resizing: true,
            last_resize: Instant::now(),
            frame_time_ms: 0.0,
            surface: None,
            drag_primary: false,
            drag_secondary: false,
            changing_iter: false,
            drag_last: (0.0, 0.0),
            backend_name: backend_display_name(&probe, initial),
            probe,
            active_api: initial,
            double_supported,
            switching: true,
            backend_error: None,
        }
    }
}

struct Controls {
    float_btn: gtk4::ToggleButton,
    double_btn: gtk4::ToggleButton,
    set_btns: Vec<gtk4::ToggleButton>,
    hud_btn: gtk4::ToggleButton,
    fs_btn: gtk4::ToggleButton,
    cpu_btn: gtk4::ToggleButton,
    cuda_btn: gtk4::ToggleButton,
    vulkan_btn: gtk4::ToggleButton,
}

// ---------------------------------------------------------------------------
// Chunk scheduling
// ---------------------------------------------------------------------------

fn restart(st: &mut AppState) {
    st.iter_done = 0;
    st.generation = st.generation.wrapping_add(1);
    // Leave `pending` alone: an older in-flight job is discarded when its
    // frame comes back, and the next chunk is scheduled then.
}

fn request_chunk(worker: &Worker, st: &mut AppState) {
    if st.pending || st.resizing || st.switching || st.iter_done >= st.max_iter {
        return;
    }
    if st.width == 0 || st.height == 0 {
        return;
    }
    // Same split as the Qt version: a few visible steps per budget so the HUD
    // can show progress and every completed chunk is displayed.
    let step = st.iter_per_frame.min((st.max_iter / 8).max(1)).max(1);
    let begin = st.iter_done;
    let end = (begin + step).min(st.max_iter);
    if end <= begin {
        return;
    }

    worker.request(Job {
        generation: st.generation,
        set: st.set,
        precision: st.precision,
        z0: st.z0,
        c0: st.c0,
        zoom: st.zoom,
        width: st.width,
        height: st.height,
        begin,
        end,
        samples: samples_for(
            st.width,
            st.height,
            end,
            st.set == SetKind::AntiBuddhabrot,
            st.quality,
        ),
        seed: (begin as u64)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(0x9e37_79b9),
    });
    st.pending = true;
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

fn switch_backend(
    st: &Rc<RefCell<AppState>>,
    worker: &Rc<Worker>,
    area: &gtk4::DrawingArea,
    api: ComputeApi,
) {
    {
        let mut s = st.borrow_mut();
        s.switching = true;
        s.iter_done = 0;
        s.generation = s.generation.wrapping_add(1);
        s.active_api = api;
        s.backend_error = None;
    }
    worker.switch(api);
    area.queue_draw();
}

fn pan(st: &mut AppState, dx: f64, dy: f64) {
    let d = st.width.max(st.height) as f64;
    if d == 0.0 {
        return;
    }
    let sx = st.zoom * dx / d;
    let sy = st.zoom * dy / d;
    match st.set {
        SetKind::Julia => {
            if st.drag_secondary {
                st.c0.0 += sx;
                st.c0.1 -= sy;
            } else {
                st.z0.0 -= sx;
                st.z0.1 += sy;
            }
        }
        _ => {
            if st.drag_primary {
                st.c0.0 -= sx;
                st.c0.1 += sy;
            } else {
                st.z0.0 += sx;
                st.z0.1 -= sy;
            }
        }
    }
}

fn add_pan(
    area: &gtk4::DrawingArea,
    state: &Rc<RefCell<AppState>>,
    worker: &Rc<Worker>,
    button: u32,
    primary: bool,
) {
    let gesture = gtk4::GestureDrag::new();
    gesture.set_button(button);

    let st = state.clone();
    gesture.connect_drag_begin(move |_, _x, _y| {
        let mut s = st.borrow_mut();
        if primary {
            s.drag_primary = true;
        } else {
            s.drag_secondary = true;
        }
        s.drag_last = (0.0, 0.0);
    });

    let st = state.clone();
    let worker = worker.clone();
    let target = area.clone();
    gesture.connect_drag_update(move |_, offset_x, offset_y| {
        let mut s = st.borrow_mut();
        let (last_x, last_y) = s.drag_last;
        let dx = offset_x - last_x;
        let dy = offset_y - last_y;
        if dx == 0.0 && dy == 0.0 {
            return;
        }
        s.drag_last = (offset_x, offset_y);
        pan(&mut s, dx, dy);
        restart(&mut s);
        request_chunk(&worker, &mut s);
        drop(s);
        target.queue_draw();
    });

    let st = state.clone();
    gesture.connect_drag_end(move |_, _x, _y| {
        let mut s = st.borrow_mut();
        if primary {
            s.drag_primary = false;
        } else {
            s.drag_secondary = false;
        }
    });

    area.add_controller(gesture);
}

fn clamp_iter(st: &mut AppState, increase: bool) {
    if increase {
        st.max_iter = (st.max_iter + (st.max_iter >> 1)).min(MAX_ITER_CAP);
    } else {
        st.max_iter = (st.max_iter - (st.max_iter >> 2)).max(1);
    }
}

fn add_click(
    area: &gtk4::DrawingArea,
    state: &Rc<RefCell<AppState>>,
    worker: &Rc<Worker>,
    button: u32,
    action: ClickAction,
) {
    let gesture = gtk4::GestureClick::new();
    gesture.set_button(button);

    let st = state.clone();
    let worker = worker.clone();
    let target = area.clone();
    gesture.connect_pressed(move |_gesture, n_press, _x, _y| {
        let mut s = st.borrow_mut();
        match action {
            ClickAction::ResetPrimary if n_press == 2 => {
                s.c0 = (0.0, 0.0);
                restart(&mut s);
                request_chunk(&worker, &mut s);
                drop(s);
                target.queue_draw();
            }
            ClickAction::ResetSecondary if n_press == 2 => {
                s.z0 = (0.0, 0.0);
                restart(&mut s);
                request_chunk(&worker, &mut s);
                drop(s);
                target.queue_draw();
            }
            ClickAction::ChangeIterations => {
                s.changing_iter = true;
            }
            ClickAction::IterDown => {
                clamp_iter(&mut s, false);
                restart(&mut s);
                request_chunk(&worker, &mut s);
                drop(s);
                target.queue_draw();
            }
            ClickAction::IterUp => {
                clamp_iter(&mut s, true);
                restart(&mut s);
                request_chunk(&worker, &mut s);
                drop(s);
                target.queue_draw();
            }
            _ => {}
        }
    });

    if let ClickAction::ChangeIterations = action {
        let st = state.clone();
        gesture.connect_released(move |_, _n_press, _x, _y| {
            st.borrow_mut().changing_iter = false;
        });
    }

    area.add_controller(gesture);
}

#[derive(Clone, Copy)]
enum ClickAction {
    ResetPrimary,
    ResetSecondary,
    ChangeIterations,
    IterDown,
    IterUp,
}

// ---------------------------------------------------------------------------
// HUD
// ---------------------------------------------------------------------------

fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        "0".to_string()
    } else if (1e-4..1e6).contains(&v.abs()) {
        format!("{v}")
    } else {
        format!("{v:e}")
    }
}

fn hud_rows(s: &AppState) -> Vec<String> {
    let calculating = s.resizing || s.pending || s.iter_done < s.max_iter;
    vec![
        format!("z: {} + i*{}", fmt_g(s.z0.0), fmt_g(s.z0.1)),
        format!("c: {} + i*{}", fmt_g(s.c0.0), fmt_g(s.c0.1)),
        format!("Zoom: {}", fmt_g(s.max_zoom / s.zoom)),
        if s.iter_done < s.max_iter {
            format!(
                "Iterations: {} {:3.1}%",
                s.max_iter,
                100.0 * s.iter_done as f64 / s.max_iter as f64
            )
        } else {
            format!("Iterations: {}", s.max_iter)
        },
        if matches!(s.set, SetKind::Buddhabrot | SetKind::AntiBuddhabrot) {
            format!(
                "Quality: {:.2}x ({} orbits/px)",
                s.quality,
                samples_for(
                    s.width,
                    s.height,
                    s.max_iter,
                    s.set == SetKind::AntiBuddhabrot,
                    s.quality,
                )
            )
        } else {
            format!("Quality: {:.2}x", s.quality)
        },
        format!(
            "Fps: {:.2}",
            if s.frame_time_ms > 0.0 {
                1000.0 / s.frame_time_ms
            } else {
                0.0
            }
        ),
        format!("Kernel: {}", s.precision.name()),
        format!("Backend: {}", s.backend_name),
        format!("Area: {}x{}", s.width, s.height),
        format!(
            "Status: {}",
            if calculating {
                "Calculating..."
            } else if s.backend_error.is_some() {
                "Backend error (see console)"
            } else {
                "Ready"
            }
        ),
    ]
}

fn draw_hud(cr: &cairo::Context, s: &AppState) {
    let rows = hud_rows(s);
    let line = 16.0;
    let margin = 10.0;
    let panel_width = 320.0;
    let panel_height = rows.len() as f64 * line + 2.0 * margin;

    cr.set_source_rgba(0.0, 0.0, 0.0, 0.45);
    cr.rectangle(0.0, 0.0, panel_width, panel_height);
    let _ = cr.fill();

    let _ = cr.select_font_face(
        "monospace",
        cairo::FontSlant::Normal,
        cairo::FontWeight::Normal,
    );
    cr.set_font_size(13.0);
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.95);
    for (i, row) in rows.iter().enumerate() {
        cr.move_to(margin, margin + 12.0 + i as f64 * line);
        let _ = cr.show_text(row);
    }
}

// ---------------------------------------------------------------------------
// Menus and shortcuts
// ---------------------------------------------------------------------------

fn sync_controls(st: &AppState, controls: &Controls, ui_sync: &Cell<bool>) {
    ui_sync.set(true);
    if controls.float_btn.is_active() != (st.precision == Precision::Float) {
        controls
            .float_btn
            .set_active(st.precision == Precision::Float);
    }
    if controls.double_btn.is_active() != (st.precision == Precision::Double) {
        controls
            .double_btn
            .set_active(st.precision == Precision::Double);
    }
    controls.double_btn.set_sensitive(st.double_supported);
    for (button, set) in controls.set_btns.iter().zip(SetKind::ALL) {
        if button.is_active() != (st.set == set) {
            button.set_active(st.set == set);
        }
    }
    if controls.hud_btn.is_active() != st.show_hud {
        controls.hud_btn.set_active(st.show_hud);
    }
    if controls.fs_btn.is_active() != st.fullscreen {
        controls.fs_btn.set_active(st.fullscreen);
    }

    let active = st.active_api;
    if controls.cpu_btn.is_active() != (active == ComputeApi::Cpu) {
        controls.cpu_btn.set_active(active == ComputeApi::Cpu);
    }
    if controls.cuda_btn.is_active() != (active == ComputeApi::Cuda) {
        controls.cuda_btn.set_active(active == ComputeApi::Cuda);
    }
    if controls.vulkan_btn.is_active() != (active == ComputeApi::Vulkan) {
        controls.vulkan_btn.set_active(active == ComputeApi::Vulkan);
    }
    controls
        .cuda_btn
        .set_sensitive(st.probe.cuda_compiled && st.probe.cuda_supported);
    controls
        .vulkan_btn
        .set_sensitive(st.probe.vulkan_compiled && st.probe.vulkan_supported);

    ui_sync.set(false);
}

fn apply_fullscreen(window: &gtk4::ApplicationWindow, header: &gtk4::HeaderBar, on: bool) {
    if on {
        window.fullscreen();
    } else {
        window.unfullscreen();
    }
    header.set_visible(!on);
}

#[derive(Clone, Copy)]
enum Action {
    Close,
    Precision(Precision),
    Set(SetKind),
    Reset,
    ToggleHud,
    ToggleFullscreen,
    QualityUp,
    QualityDown,
}

fn action_for(key: gdk::Key) -> Option<Action> {
    Some(match key {
        gdk::Key::q | gdk::Key::Q => Action::Close,
        gdk::Key::f | gdk::Key::F => Action::Precision(Precision::Float),
        gdk::Key::d | gdk::Key::D => Action::Precision(Precision::Double),
        gdk::Key::h | gdk::Key::H => Action::ToggleHud,
        gdk::Key::m | gdk::Key::M => Action::Set(SetKind::Mandelbrot),
        gdk::Key::j | gdk::Key::J => Action::Set(SetKind::Julia),
        gdk::Key::b | gdk::Key::B => Action::Set(SetKind::Buddhabrot),
        gdk::Key::a | gdk::Key::A => Action::Set(SetKind::AntiBuddhabrot),
        gdk::Key::l | gdk::Key::L => Action::Set(SetKind::LogisticMap),
        gdk::Key::r | gdk::Key::R => Action::Reset,
        gdk::Key::plus | gdk::Key::equal | gdk::Key::KP_Add => Action::QualityUp,
        gdk::Key::minus | gdk::Key::KP_Subtract => Action::QualityDown,
        gdk::Key::F11 => Action::ToggleFullscreen,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Application
// ---------------------------------------------------------------------------

pub fn build(app: &gtk4::Application) {
    let window = gtk4::ApplicationWindow::builder()
        .application(app)
        .title("mandel-rs")
        .default_width(1024)
        .default_height(768)
        .build();

    let drawing = gtk4::DrawingArea::new();
    drawing.set_hexpand(true);
    drawing.set_vexpand(true);
    drawing.set_size_request(320, 256);
    drawing.set_focusable(true);

    let probe = backend::probe_backends();
    let initial = backend::preferred_api(&probe);
    let state = Rc::new(RefCell::new(AppState::new(probe.clone(), initial)));
    let worker = Rc::new(Worker::spawn());
    let ui_sync = Rc::new(Cell::new(false));

    // --- header bar and popover menu -------------------------------------
    let header = gtk4::HeaderBar::new();
    header.set_title_widget(Some(&gtk4::Label::new(Some("mandel-rs"))));

    let popover = gtk4::Popover::new();
    let content = gtk4::Box::new(gtk4::Orientation::Vertical, 6);
    content.set_margin_top(10);
    content.set_margin_bottom(10);
    content.set_margin_start(10);
    content.set_margin_end(10);

    let section = |text: &str| {
        let label = gtk4::Label::new(None);
        label.set_markup(&format!("<b>{text}</b>"));
        label.set_xalign(0.0);
        label
    };

    content.append(&section("Kernel"));
    let kernel_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
    let float_btn = gtk4::ToggleButton::with_label("Float");
    let double_btn = gtk4::ToggleButton::with_label("Double");
    float_btn.set_group(Some(&double_btn));
    double_btn.set_active(true);
    kernel_row.append(&float_btn);
    kernel_row.append(&double_btn);
    content.append(&kernel_row);

    let backend_section = gtk4::Box::new(gtk4::Orientation::Vertical, 6);
    backend_section.append(&section("Backend"));
    let cpu_btn = gtk4::ToggleButton::with_label("CPU (rayon)");
    let cuda_btn = gtk4::ToggleButton::with_label("CUDA compute");
    let vulkan_btn = gtk4::ToggleButton::with_label("Vulkan compute");
    cpu_btn.set_group(Some(&cuda_btn));
    vulkan_btn.set_group(Some(&cuda_btn));
    match initial {
        ComputeApi::Cpu => cpu_btn.set_active(true),
        ComputeApi::Cuda => cuda_btn.set_active(true),
        ComputeApi::Vulkan => vulkan_btn.set_active(true),
    }
    cuda_btn.set_sensitive(probe.cuda_compiled && probe.cuda_supported);
    vulkan_btn.set_sensitive(probe.vulkan_compiled && probe.vulkan_supported);
    for button in [&cpu_btn, &cuda_btn, &vulkan_btn] {
        button.set_halign(gtk4::Align::Fill);
        backend_section.append(button);
    }
    backend_section.set_visible(backend::compiled_backend_count() > 1);
    content.append(&backend_section);

    content.append(&section("Fractal"));
    let set_btns: Vec<gtk4::ToggleButton> = SetKind::ALL
        .iter()
        .map(|set| gtk4::ToggleButton::with_label(set.name()))
        .collect();
    for button in set_btns.iter().skip(1) {
        button.set_group(Some(&set_btns[0]));
    }
    set_btns[0].set_active(true);
    for button in &set_btns {
        button.set_halign(gtk4::Align::Fill);
        content.append(button);
    }

    content.append(&gtk4::Separator::new(gtk4::Orientation::Horizontal));
    let hud_btn = gtk4::ToggleButton::with_label("Toggle Hud");
    hud_btn.set_active(true);
    hud_btn.set_halign(gtk4::Align::Fill);
    content.append(&hud_btn);

    let fs_btn = gtk4::ToggleButton::with_label("Full Screen");
    fs_btn.set_halign(gtk4::Align::Fill);
    content.append(&fs_btn);

    let button_row = gtk4::Box::new(gtk4::Orientation::Horizontal, 6);
    let reset_btn = gtk4::Button::with_label("Reset");
    let quit_btn = gtk4::Button::with_label("Quit");
    reset_btn.set_hexpand(true);
    quit_btn.set_hexpand(true);
    button_row.append(&reset_btn);
    button_row.append(&quit_btn);
    content.append(&button_row);

    popover.set_child(Some(&content));
    let menu_button = gtk4::MenuButton::builder().label("Menu").build();
    menu_button.set_popover(Some(&popover));
    header.pack_end(&menu_button);

    let controls = Rc::new(Controls {
        float_btn: float_btn.clone(),
        double_btn: double_btn.clone(),
        set_btns: set_btns.clone(),
        hud_btn: hud_btn.clone(),
        fs_btn: fs_btn.clone(),
        cpu_btn: cpu_btn.clone(),
        cuda_btn: cuda_btn.clone(),
        vulkan_btn: vulkan_btn.clone(),
    });

    window.set_titlebar(Some(&header));
    window.set_child(Some(&drawing));

    // --- drawing ----------------------------------------------------------
    {
        let st = state.clone();
        drawing.set_draw_func(move |_area, cr, width, height| {
            let s = st.borrow();
            cr.set_source_rgb(0.0, 0.0, 0.0);
            let _ = cr.paint();

            if let Some(surface) = s.surface.as_ref() {
                let iw = surface.width() as f64;
                let ih = surface.height() as f64;
                if iw > 0.0 && ih > 0.0 && width > 0 && height > 0 {
                    // Keep the last frame visible while a resize settles.
                    let _ = cr.save();
                    cr.scale(width as f64 / iw, height as f64 / ih);
                    let _ = cr.set_source_surface(surface, 0.0, 0.0);
                    let _ = cr.paint();
                    let _ = cr.restore();
                }
            }

            if s.show_hud {
                draw_hud(cr, &s);
            }
        });
    }

    // --- precision and set selection -------------------------------------
    {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let sync = ui_sync.clone();
        float_btn.connect_toggled(move |button| {
            if sync.get() || !button.is_active() {
                return;
            }
            {
                let mut s = st.borrow_mut();
                if s.precision == Precision::Float {
                    return;
                }
                s.precision = Precision::Float;
                restart(&mut s);
            }
            let mut s = st.borrow_mut();
            request_chunk(&worker, &mut s);
            drop(s);
            target.queue_draw();
        });
    }
    {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let sync = ui_sync.clone();
        double_btn.connect_toggled(move |button| {
            if sync.get() || !button.is_active() {
                return;
            }
            {
                let mut s = st.borrow_mut();
                if s.precision == Precision::Double {
                    return;
                }
                s.precision = Precision::Double;
                restart(&mut s);
            }
            let mut s = st.borrow_mut();
            request_chunk(&worker, &mut s);
            drop(s);
            target.queue_draw();
        });
    }
    for (index, set) in SetKind::ALL.iter().copied().enumerate() {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let sync = ui_sync.clone();
        set_btns[index].connect_toggled(move |button| {
            if sync.get() || !button.is_active() {
                return;
            }
            {
                let mut s = st.borrow_mut();
                if s.set == set {
                    return;
                }
                s.set = set;
                restart(&mut s);
            }
            let mut s = st.borrow_mut();
            request_chunk(&worker, &mut s);
            drop(s);
            target.queue_draw();
        });
    }

    for (button, api) in [
        (&cpu_btn, ComputeApi::Cpu),
        (&cuda_btn, ComputeApi::Cuda),
        (&vulkan_btn, ComputeApi::Vulkan),
    ] {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let sync = ui_sync.clone();
        button.connect_toggled(move |button| {
            if sync.get() || !button.is_active() {
                return;
            }
            switch_backend(&st, &worker, &target, api);
        });
    }

    // --- HUD, reset, fullscreen, quit -------------------------------------
    {
        let st = state.clone();
        let target = drawing.clone();
        let sync = ui_sync.clone();
        hud_btn.connect_toggled(move |button| {
            if sync.get() {
                return;
            }
            st.borrow_mut().show_hud = button.is_active();
            target.queue_draw();
        });
    }
    {
        let st = state.clone();
        let window_c = window.clone();
        let header_c = header.clone();
        let target = drawing.clone();
        let sync = ui_sync.clone();
        fs_btn.connect_toggled(move |button| {
            if sync.get() {
                return;
            }
            let on = button.is_active();
            st.borrow_mut().fullscreen = on;
            apply_fullscreen(&window_c, &header_c, on);
            target.queue_draw();
        });
    }
    {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        reset_btn.connect_clicked(move |_| {
            let mut s = st.borrow_mut();
            s.z0 = (0.0, 0.0);
            s.c0 = (0.0, 0.0);
            s.zoom = s.max_zoom;
            restart(&mut s);
            request_chunk(&worker, &mut s);
            drop(s);
            target.queue_draw();
        });
    }
    {
        let window_c = window.clone();
        quit_btn.connect_clicked(move |_| window_c.close());
    }

    // --- mouse input ------------------------------------------------------
    add_pan(&drawing, &state, &worker, gdk::BUTTON_PRIMARY, true);
    add_pan(&drawing, &state, &worker, gdk::BUTTON_SECONDARY, false);
    add_click(
        &drawing,
        &state,
        &worker,
        gdk::BUTTON_PRIMARY,
        ClickAction::ResetPrimary,
    );
    add_click(
        &drawing,
        &state,
        &worker,
        gdk::BUTTON_SECONDARY,
        ClickAction::ResetSecondary,
    );
    add_click(
        &drawing,
        &state,
        &worker,
        gdk::BUTTON_MIDDLE,
        ClickAction::ChangeIterations,
    );
    add_click(&drawing, &state, &worker, 8, ClickAction::IterDown);
    add_click(&drawing, &state, &worker, 9, ClickAction::IterUp);

    {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let scroll = gtk4::EventControllerScroll::new(gtk4::EventControllerScrollFlags::VERTICAL);
        scroll.connect_scroll(move |_, _dx, dy| {
            if dy == 0.0 {
                return glib::Propagation::Proceed;
            }
            let mut s = st.borrow_mut();
            if s.changing_iter {
                clamp_iter(&mut s, dy < 0.0);
            } else {
                let notches: f64 = -dy; // GTK scroll up is negative
                let factor: f64 = (1.0 - 0.12 * notches).clamp(0.5, 2.0);
                let min_dim = s.width.min(s.height).max(1) as f64;
                let eps = match s.precision {
                    Precision::Float => f32::EPSILON as f64,
                    Precision::Double => f64::EPSILON,
                };
                let limit = 0.5 * min_dim * eps;
                s.zoom = (s.zoom * factor).clamp(limit, s.max_zoom);
            }
            restart(&mut s);
            request_chunk(&worker, &mut s);
            drop(s);
            target.queue_draw();
            glib::Propagation::Stop
        });
        drawing.add_controller(scroll);
    }

    // --- keyboard shortcuts ----------------------------------------------
    {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let window_c = window.clone();
        let header_c = header.clone();
        let controls_c = controls.clone();
        let sync = ui_sync.clone();
        let key = gtk4::EventControllerKey::new();
        key.set_propagation_phase(gtk4::PropagationPhase::Capture);
        key.connect_key_pressed(move |_, keyval, _code, _mods| {
            let Some(action) = action_for(keyval) else {
                return glib::Propagation::Proceed;
            };

            let mut need_render = false;
            let mut fullscreen = None;
            {
                let mut s = st.borrow_mut();
                match action {
                    Action::Close => {
                        drop(s);
                        window_c.close();
                        return glib::Propagation::Stop;
                    }
                    Action::Precision(precision) => {
                        if precision == Precision::Double && !s.double_supported {
                            // The active backend has no FP64 kernels.
                        } else if s.precision != precision {
                            s.precision = precision;
                            restart(&mut s);
                            need_render = true;
                        }
                    }
                    Action::Set(set) => {
                        if s.set != set {
                            s.set = set;
                            restart(&mut s);
                            need_render = true;
                        }
                    }
                    Action::Reset => {
                        s.z0 = (0.0, 0.0);
                        s.c0 = (0.0, 0.0);
                        s.zoom = s.max_zoom;
                        restart(&mut s);
                        need_render = true;
                    }
                    Action::ToggleHud => {
                        s.show_hud = !s.show_hud;
                    }
                    Action::ToggleFullscreen => {
                        s.fullscreen = !s.fullscreen;
                        fullscreen = Some(s.fullscreen);
                    }
                    Action::QualityUp | Action::QualityDown => {
                        let factor = if matches!(action, Action::QualityUp) {
                            1.5
                        } else {
                            1.0 / 1.5
                        };
                        s.quality = (s.quality * factor).clamp(0.25, 64.0);
                        restart(&mut s);
                        need_render = true;
                    }
                }
            }

            if let Some(on) = fullscreen {
                apply_fullscreen(&window_c, &header_c, on);
            }
            if need_render {
                let mut s = st.borrow_mut();
                request_chunk(&worker, &mut s);
            }
            sync_controls(&st.borrow(), &controls_c, &sync);
            target.queue_draw();
            glib::Propagation::Stop
        });
        window.add_controller(key);
    }

    // --- resize handling --------------------------------------------------
    {
        let st = state.clone();
        drawing.connect_resize(move |_area, width, height| {
            let mut s = st.borrow_mut();
            let width = width.max(1) as u32;
            let height = height.max(1) as u32;
            if s.width == width && s.height == height {
                return;
            }
            s.width = width;
            s.height = height;
            s.resizing = true;
            s.last_resize = Instant::now();
            s.generation = s.generation.wrapping_add(1);
            s.iter_done = 0;
        });
    }

    // --- completion polling ----------------------------------------------
    {
        let st = state.clone();
        let worker = worker.clone();
        let target = drawing.clone();
        let controls = controls.clone();
        let sync = ui_sync.clone();
        glib::timeout_add_local(Duration::from_millis(8), move || {
            let mut got_frame = false;
            let mut sync_ui = false;
            {
                let mut s = st.borrow_mut();

                // Let the window settle before rendering at a new size.
                if s.resizing && s.last_resize.elapsed() >= Duration::from_millis(150) {
                    s.resizing = false;
                    s.iter_done = 0;
                }

                while let Some(event) = worker.try_event() {
                    match event {
                        Event::Frame(frame) => {
                            let current = frame.generation == s.generation
                                && !s.resizing
                                && !s.switching
                                && frame.width == s.width
                                && frame.height == s.height;
                            s.pending = false;
                            if current {
                                s.iter_done = frame.end;
                                s.frame_time_ms = frame.compute_ms;
                                match cairo::ImageSurface::create_for_data(
                                    frame.bgra,
                                    cairo::Format::ARgb32,
                                    frame.width as i32,
                                    frame.height as i32,
                                    (frame.width * 4) as i32,
                                ) {
                                    Ok(surface) => {
                                        s.surface = Some(surface);
                                        got_frame = true;
                                    }
                                    Err(error) => {
                                        eprintln!(
                                            "mandel-rs: cannot create image surface: {error}"
                                        );
                                    }
                                }
                            }
                        }
                        Event::Backend(info) => {
                            s.switching = false;
                            s.active_api = info.api;
                            s.backend_name = info.name;
                            s.double_supported = info.double_supported;
                            s.backend_error = info.error;
                            if !s.double_supported && s.precision == Precision::Double {
                                s.precision = Precision::Float;
                                s.iter_done = 0;
                                s.generation = s.generation.wrapping_add(1);
                            }
                            sync_ui = true;
                        }
                    }
                }

                if !s.pending && !s.resizing && !s.switching && s.iter_done < s.max_iter {
                    request_chunk(&worker, &mut s);
                }
            }

            if sync_ui {
                sync_controls(&st.borrow(), &controls, &sync);
            }
            if got_frame {
                target.queue_draw();
            }
            glib::ControlFlow::Continue
        });
    }

    sync_controls(&state.borrow(), &controls, &ui_sync);
    worker.switch(initial);
    drawing.grab_focus();
    window.present();
}
