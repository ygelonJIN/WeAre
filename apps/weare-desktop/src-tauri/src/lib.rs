mod canvas;

use canvas::NativeCanvas;
use lightcraft_develop::DevelopSettings;
use lightcraft_pipeline::{RenderRequest, SourceInfo};
use lightcraft_raster::Rgb32f;
use serde::Serialize;
use std::sync::{Arc, Mutex};
use tauri::{Manager, State, WindowEvent};

struct AppState {
    canvas: Mutex<Option<NativeCanvas>>,
    source: Mutex<Option<(Arc<Rgb32f>, SourceInfo)>>,
    settings: Mutex<DevelopSettings>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PhotoLoaded {
    width: usize,
    height: usize,
    filename: String,
}

fn render_and_present(state: &AppState) -> Result<(), String> {
    let source_guard = state.source.lock().map_err(|_| "source lock poisoned")?;
    let Some((ref rgb, ref info)) = *source_guard else {
        return Ok(());
    };
    let settings = state.settings.lock().map_err(|_| "settings lock poisoned")?.clone();
    let req = RenderRequest::fit(rgb.width.max(1), rgb.height.max(1));

    let rendered = lightcraft_gpu::render(rgb, info, &settings, &req, None)
        .unwrap_or_else(|| lightcraft_pipeline::render(rgb, info, &settings, &req));

    let w = rendered.image.width as u32;
    let h = rendered.image.height as u32;
    let bytes: &[u8] = bytemuck::cast_slice(&rendered.image.data);

    let mut canvas_guard = state.canvas.lock().map_err(|_| "canvas lock poisoned")?;
    if let Some(ref mut canvas) = *canvas_guard {
        canvas.upload_rgba8(w, h, bytes)?;
    }
    Ok(())
}

#[tauri::command]
fn open_photo(path: String, state: State<'_, AppState>) -> Result<PhotoLoaded, String> {
    let clean_path = path.trim().trim_matches('\'').trim_matches('"').to_string();
    let bytes = std::fs::read(&clean_path).map_err(|e| format!("failed to read {clean_path}: {e}"))?;
    let (rgb, info) = lightcraft_engine::files::load_bytes(&bytes, 2560)?;
    let width = rgb.width;
    let height = rgb.height;
    let filename = std::path::Path::new(&clean_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("photo")
        .to_string();

    {
        let mut src = state.source.lock().map_err(|_| "source lock poisoned")?;
        *src = Some((Arc::new(rgb), info));
    }
    {
        let mut s = state.settings.lock().map_err(|_| "settings lock poisoned")?;
        *s = DevelopSettings::default();
    }
    render_and_present(&state)?;
    Ok(PhotoLoaded { width, height, filename })
}

#[tauri::command]
fn set_develop_param(key: String, value: f64, state: State<'_, AppState>) -> Result<(), String> {
    {
        let mut s = state.settings.lock().map_err(|_| "settings lock poisoned")?;
        match key.as_str() {
            "exposure" => s.light.exposure = value.clamp(-5.0, 5.0),
            "contrast" => s.light.contrast = value.clamp(-100.0, 100.0),
            "highlights" => s.light.highlights = value.clamp(-100.0, 100.0),
            "shadows" => s.light.shadows = value.clamp(-100.0, 100.0),
            "whites" => s.light.whites = value.clamp(-100.0, 100.0),
            "blacks" => s.light.blacks = value.clamp(-100.0, 100.0),
            "temp" => s.wb.temp = value,
            "tint" => s.wb.tint = value.clamp(-150.0, 150.0),
            "vibrance" => s.color.vibrance = value.clamp(-100.0, 100.0),
            "saturation" => s.color.saturation = value.clamp(-100.0, 100.0),
            "clarity" => s.effects.clarity = value.clamp(-100.0, 100.0),
            "dehaze" => s.effects.dehaze = value.clamp(-100.0, 100.0),
            "vignette" => s.vignette.amount = value.clamp(-100.0, 100.0),
            "grain" => s.grain.amount = value.clamp(0.0, 100.0),
            "sharpness" => s.detail.sharpen_amount = value.clamp(0.0, 150.0),
            _ => {}
        }
    }
    render_and_present(&state)
}

#[tauri::command]
fn set_exposure(value: f64, state: State<'_, AppState>) -> Result<(), String> {
    {
        let mut s = state.settings.lock().map_err(|_| "settings lock poisoned")?;
        s.light.exposure = value.clamp(-5.0, 5.0);
    }
    render_and_present(&state)
}

#[tauri::command]
fn set_viewport(pan_x: f32, pan_y: f32, zoom: f32, dark_mode: bool, state: State<'_, AppState>) -> Result<(), String> {
    let mut canvas_guard = state.canvas.lock().map_err(|_| "canvas lock poisoned")?;
    if let Some(ref mut canvas) = *canvas_guard {
        canvas.set_viewport(pan_x, pan_y, zoom, dark_mode)?;
    }
    Ok(())
}

#[tauri::command]
fn reset_develop(state: State<'_, AppState>) -> Result<(), String> {
    {
        let mut s = state.settings.lock().map_err(|_| "settings lock poisoned")?;
        *s = DevelopSettings::default();
    }
    render_and_present(&state)
}

pub fn run() {
    tauri::Builder::default()
        .manage(AppState {
            canvas: Mutex::new(None),
            source: Mutex::new(None),
            settings: Mutex::new(DevelopSettings::default()),
        })
        .setup(|app| {
            let window = app.get_webview_window("main").ok_or("main window missing")?;
            let canvas = NativeCanvas::new(&window).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            let state = app.state::<AppState>();
            let mut guard = state.canvas.lock().map_err(|_| std::io::Error::new(std::io::ErrorKind::Other, "canvas lock poisoned"))?;
            *guard = Some(canvas);
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::Resized(size) = event {
                let state = window.state::<AppState>();
                if let Ok(mut guard) = state.canvas.lock()
                    && let Some(ref mut canvas) = *guard
                {
                    let _ = canvas.resize(size.width, size.height);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![open_photo, set_exposure, set_develop_param, set_viewport, reset_develop])
        .run(tauri::generate_context!())
        .expect("error while running WeAre desktop");
}
