mod canvas;

use canvas::NativeCanvas;
use lightcraft_catalog::PhotoId;
use lightcraft_codecs::encode::{ChromaSubsampling, EncodeImage, EncodeMeta, encode_jpeg};
use lightcraft_color::transfer::srgb_to_linear;
use lightcraft_develop::DevelopSettings;
use lightcraft_geom::{Orientation, Rect};
use lightcraft_engine::export::{
    ExportFormat, ExportOptions, MetadataPolicy, Resize, ResizeMode, export_photo,
};
use lightcraft_engine::import::{ImportMode, import as import_paths};
use lightcraft_engine::media::SourceLevel;
use lightcraft_engine::Session;
use lightcraft_pipeline::{OutputSpace, RenderRequest, SourceInfo};
use lightcraft_raster::Rgb32f;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::{Manager, State, WindowEvent};

struct AppState {
    canvas: Mutex<Option<NativeCanvas>>,
    session: Mutex<Session>,
    cached_source: Mutex<Option<(u64, Arc<Rgb32f>, SourceInfo)>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DevelopDto {
    exposure: f64,
    contrast: f64,
    highlights: f64,
    shadows: f64,
    whites: f64,
    blacks: f64,
    temp: f64,
    tint: f64,
    vibrance: f64,
    saturation: f64,
    clarity: f64,
    dehaze: f64,
    vignette: f64,
    grain: f64,
    sharpness: f64,
    profile_id: String,
    profile_amount: f64,
    crop_x0: f64,
    crop_y0: f64,
    crop_x1: f64,
    crop_y1: f64,
    crop_angle: f64,
    flip_h: bool,
    rotate90: i32,
}

impl From<&DevelopSettings> for DevelopDto {
    fn from(s: &DevelopSettings) -> Self {
        Self {
            exposure: s.light.exposure,
            contrast: s.light.contrast,
            highlights: s.light.highlights,
            shadows: s.light.shadows,
            whites: s.light.whites,
            blacks: s.light.blacks,
            temp: s.wb.temp,
            tint: s.wb.tint,
            vibrance: s.color.vibrance,
            saturation: s.color.saturation,
            clarity: s.effects.clarity,
            dehaze: s.effects.dehaze,
            vignette: s.vignette.amount,
            grain: s.grain.amount,
            sharpness: s.detail.sharpen_amount,
            profile_id: s.profile.id.clone(),
            profile_amount: s.profile.amount,
            crop_x0: s.crop.geometry.rect.x0,
            crop_y0: s.crop.geometry.rect.y0,
            crop_x1: s.crop.geometry.rect.x1,
            crop_y1: s.crop.geometry.rect.y1,
            crop_angle: s.crop.geometry.angle,
            flip_h: s.crop.flip_h,
            rotate90: match s.orientation {
                Orientation::Rotate90 => 90,
                Orientation::Rotate180 => 180,
                Orientation::Rotate270 => 270,
                _ => 0,
            },
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LibraryItem {
    id: u64,
    filename: String,
    fmt: String,
    width: u32,
    height: u32,
    file_bytes: u64,
    cam: String,
    lens: String,
    edited: bool,
    rating: u8,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PhotoLoaded {
    id: u64,
    width: usize,
    height: usize,
    filename: String,
    file_bytes: u64,
    cam: String,
    lens: String,
    develop: DevelopDto,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExportReq {
    fmt: String,
    quality: u8,
    lut_size: usize,
    scale: String,
    color_space: String,
    keep_exif: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ExportDone {
    output_path: String,
    file_bytes: u64,
    width: usize,
    height: usize,
}

fn format_lens_summary(p: &lightcraft_catalog::Photo) -> String {
    let mut parts = Vec::new();
    if let Some(f) = p.meta.focal_mm {
        parts.push(format!("{:.0}mm", f));
    }
    if let Some(a) = p.meta.aperture {
        parts.push(format!("f/{:.1}", a));
    }
    if !p.meta.shutter.is_empty() {
        parts.push(format!("{}s", p.meta.shutter));
    }
    if let Some(iso) = p.meta.iso {
        parts.push(format!("ISO {iso}"));
    }
    if parts.is_empty() {
        format!("{}×{}", p.width, p.height)
    } else {
        parts.join(" · ")
    }
}

fn photo_to_library_item(p: &lightcraft_catalog::Photo) -> LibraryItem {
    let fmt_upper = p.format.to_ascii_uppercase();
    let fmt = if ["ARW", "DNG", "CR2", "CR3", "NEF", "RAF", "RW2", "PEF", "ORF"].contains(&fmt_upper.as_str()) {
        "RAW".to_string()
    } else if fmt_upper == "HEIC" || fmt_upper == "HEIF" {
        "HEIF".to_string()
    } else if fmt_upper == "JPEG" || fmt_upper == "JPG" {
        "JPG".to_string()
    } else {
        fmt_upper
    };
    LibraryItem {
        id: p.id.0,
        filename: p.file_name.clone(),
        fmt,
        width: p.width,
        height: p.height,
        file_bytes: p.file_size,
        cam: if p.meta.camera.is_empty() { "CAMERA".into() } else { p.meta.camera.clone() },
        lens: format_lens_summary(p),
        edited: *p.develop != DevelopSettings::default(),
        rating: p.rating,
    }
}

fn ensure_source_cached(
    session: &mut Session,
    cached_guard: &mut Option<(u64, Arc<Rgb32f>, SourceInfo)>,
    id: PhotoId,
) -> Result<(Arc<Rgb32f>, SourceInfo), String> {
    if let Some((cid, rgb, info)) = cached_guard.as_ref() {
        if *cid == id.0 {
            return Ok((Arc::clone(rgb), info.clone()));
        }
    }
    let rgb = session.source_now(id, SourceLevel::Preview)?;
    let info = session.source_info(id);
    *cached_guard = Some((id.0, Arc::clone(&rgb), info.clone()));
    Ok((rgb, info))
}

fn render_active_to_canvas(state: &AppState) -> Result<(), String> {
    let (rgb, info, settings) = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let Some(id) = session.active() else {
            return Ok(());
        };
        let settings = session
            .develop_of(id)
            .map(|d| (*d).clone())
            .unwrap_or_default();
        let mut cached = state.cached_source.lock().map_err(|_| "cache lock poisoned")?;
        let (rgb, info) = ensure_source_cached(&mut session, &mut cached, id)?;
        (rgb, info, settings)
    };

    let req = RenderRequest::fit(rgb.width.max(1), rgb.height.max(1));
    let rendered = lightcraft_gpu::render(&rgb, &info, &settings, &req, None)
        .unwrap_or_else(|| lightcraft_pipeline::render(&rgb, &info, &settings, &req));

    let w = rendered.image.width as u32;
    let h = rendered.image.height as u32;
    let bytes: &[u8] = bytemuck::cast_slice(&rendered.image.data);

    let mut canvas_guard = state.canvas.lock().map_err(|_| "canvas lock poisoned")?;
    if let Some(ref mut canvas) = *canvas_guard {
        canvas.upload_rgba8(w, h, bytes)?;
    }
    Ok(())
}

fn build_photo_loaded(session: &Session, id: PhotoId) -> Result<PhotoLoaded, String> {
    let p = session
        .catalog
        .photo(id)
        .ok_or_else(|| format!("photo {} not found in catalog", id.0))?;
    Ok(PhotoLoaded {
        id: id.0,
        width: p.width as usize,
        height: p.height as usize,
        filename: p.file_name.clone(),
        file_bytes: p.file_size,
        cam: if p.meta.camera.is_empty() { "CAMERA".into() } else { p.meta.camera.clone() },
        lens: format_lens_summary(p),
        develop: DevelopDto::from(p.develop.as_ref()),
    })
}

fn unique_output_path(dir: &PathBuf, stem: &str, ext: &str) -> PathBuf {
    let mut candidate = dir.join(format!("{stem}.{ext}"));
    let mut idx = 1;
    while candidate.exists() {
        candidate = dir.join(format!("{stem}_{idx}.{ext}"));
        idx += 1;
    }
    candidate
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) & 63] as char);
        out.push(TABLE[(n >> 12) & 63] as char);
        out.push(if chunk.len() > 1 { TABLE[(n >> 6) & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[n & 63] as char } else { '=' });
    }
    out
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LutItem {
    id: String,
    name: String,
    group: String,
    builtin: bool,
}

fn bake_cube_lut(settings: &DevelopSettings, size: usize) -> String {
    let n = size.clamp(17, 65);
    let mut point_settings = settings.clone();
    point_settings.crop = Default::default();
    point_settings.geometry = Default::default();
    point_settings.effects = Default::default();
    point_settings.vignette = Default::default();
    point_settings.grain = Default::default();
    point_settings.detail = Default::default();
    point_settings.masks.clear();
    point_settings.spots.clear();
    point_settings.red_eye.clear();
    point_settings.lens_blur = Default::default();

    let total = n * n * n;
    let mut lattice = Rgb32f::new(n * n, n);
    let mut idx = 0usize;
    for b in 0..n {
        let bf = srgb_to_linear(b as f32 / (n - 1) as f32);
        for g in 0..n {
            let gf = srgb_to_linear(g as f32 / (n - 1) as f32);
            for r in 0..n {
                let rf = srgb_to_linear(r as f32 / (n - 1) as f32);
                lattice.data[idx] = [rf, gf, bf];
                idx += 1;
            }
        }
    }

    let req = RenderRequest::fit(n * n, n);
    let out = lightcraft_pipeline::render(&lattice, &SourceInfo::default(), &point_settings, &req);

    let mut cube = String::with_capacity(total * 28 + 128);
    cube.push_str("TITLE \"WeAre Graded LUT\"\n");
    cube.push_str(&format!("LUT_3D_SIZE {n}\n"));
    cube.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
    cube.push_str("DOMAIN_MAX 1.0 1.0 1.0\n");
    for px in out.image.data.iter().take(total) {
        let r = (px[0] as f32 / 255.0).clamp(0.0, 1.0);
        let g = (px[1] as f32 / 255.0).clamp(0.0, 1.0);
        let b = (px[2] as f32 / 255.0).clamp(0.0, 1.0);
        cube.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
    }
    cube
}

#[tauri::command]
fn list_library(state: State<'_, AppState>) -> Result<Vec<LibraryItem>, String> {
    let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
    let ids = session.visible().to_vec();
    let items = ids
        .into_iter()
        .filter_map(|id| session.catalog.photo(id).map(|p| photo_to_library_item(p)))
        .collect();
    Ok(items)
}

#[tauri::command]
fn open_photo(path: String, state: State<'_, AppState>) -> Result<PhotoLoaded, String> {
    let clean_path = path.trim().trim_matches('\'').trim_matches('"').to_string();
    let loaded = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let report = import_paths(&mut session, &[clean_path.clone()], ImportMode::Add)
            .map_err(|e| format!("import failed: {e}"))?;

        let target_id = if let Some(&id) = report.imported.first() {
            PhotoId(id)
        } else if let Some(&id) = report.restored.first() {
            PhotoId(id)
        } else if let Some(id) = report.duplicates.first().and_then(|d| d.existing) {
            PhotoId(id)
        } else if let Some((_, err)) = report.failed.first() {
            return Err(format!("import failed: {err}"));
        } else {
            return Err("no photo imported".into());
        };

        let _ = session.execute("library.select", &serde_json::json!({ "ids": [target_id.0] }));
        session.persist_if_dirty();
        build_photo_loaded(&session, target_id)?
    };
    render_active_to_canvas(&state)?;
    Ok(loaded)
}

#[tauri::command]
fn select_photo(id: u64, state: State<'_, AppState>) -> Result<PhotoLoaded, String> {
    let loaded = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let pid = PhotoId(id);
        let _ = session.execute("library.select", &serde_json::json!({ "ids": [id] }));
        build_photo_loaded(&session, pid)?
    };
    render_active_to_canvas(&state)?;
    Ok(loaded)
}

fn apply_param_to_settings(s: &mut DevelopSettings, key: &str, value: f64) {
    match key {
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
        "profileAmount" | "lutStrength" => s.profile.amount = value.clamp(0.0, 200.0),
        _ => {}
    }
}

fn resolve_target_ids(session: &Session, target_ids: Option<Vec<u64>>) -> Vec<PhotoId> {
    if let Some(ids) = target_ids {
        let valid: Vec<PhotoId> = ids
            .into_iter()
            .map(PhotoId)
            .filter(|id| session.catalog.photo(*id).is_some())
            .collect();
        if !valid.is_empty() {
            return valid;
        }
    }
    session.active().into_iter().collect()
}

#[tauri::command]
fn set_develop_param(
    key: String,
    value: f64,
    target_ids: Option<Vec<u64>>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let targets = resolve_target_ids(&session, target_ids);
        if targets.is_empty() {
            return Ok(());
        }
        for id in targets {
            let mut s = session
                .develop_of(id)
                .map(|d| (*d).clone())
                .unwrap_or_default();
            apply_param_to_settings(&mut s, key.as_str(), value);
            session
                .set_develop(id, s, &format!("Adjust {key}"))
                .map_err(|e| format!("set_develop failed: {e}"))?;
        }
        session.persist_if_dirty();
    }
    render_active_to_canvas(&state)
}

#[tauri::command]
fn set_exposure(value: f64, state: State<'_, AppState>) -> Result<(), String> {
    set_develop_param("exposure".into(), value, None, state)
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
fn reset_develop(target_ids: Option<Vec<u64>>, state: State<'_, AppState>) -> Result<Option<DevelopDto>, String> {
    let dto = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let targets = resolve_target_ids(&session, target_ids);
        if targets.is_empty() {
            return Ok(None);
        }
        let active_id = session.active();
        for id in targets {
            session
                .set_develop(id, DevelopSettings::default(), "Reset Develop")
                .map_err(|e| format!("reset failed: {e}"))?;
        }
        session.persist_if_dirty();
        active_id
            .and_then(|id| session.develop_of(id))
            .map(|d| DevelopDto::from(d.as_ref()))
    };
    render_active_to_canvas(&state)?;
    Ok(dto)
}

#[tauri::command]
fn undo_develop(state: State<'_, AppState>) -> Result<Option<DevelopDto>, String> {
    let dto = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        session.undo_step().map_err(|e| format!("{e}"))?;
        session.persist_if_dirty();
        session.active().and_then(|id| session.develop_of(id)).map(|d| DevelopDto::from(d.as_ref()))
    };
    render_active_to_canvas(&state)?;
    Ok(dto)
}

#[tauri::command]
fn redo_develop(state: State<'_, AppState>) -> Result<Option<DevelopDto>, String> {
    let dto = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        session.redo_step().map_err(|e| format!("{e}"))?;
        session.persist_if_dirty();
        session.active().and_then(|id| session.develop_of(id)).map(|d| DevelopDto::from(d.as_ref()))
    };
    render_active_to_canvas(&state)?;
    Ok(dto)
}

#[tauri::command]
fn get_thumbnail(id: u64, state: State<'_, AppState>) -> Result<String, String> {
    let job = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        session
            .thumb_job(PhotoId(id), 320)
            .ok_or_else(|| "cannot create thumbnail job".to_string())?
    };
    let result = job.run();
    let rendered = result.rendered.map_err(|e| format!("thumb render failed: {e}"))?;
    let img = EncodeImage::rgba8(&rendered.image);
    let jpeg = encode_jpeg(&img, 85, ChromaSubsampling::S420, &EncodeMeta::default())
        .map_err(|e| format!("thumb encode failed: {e}"))?;
    Ok(format!("data:image/jpeg;base64,{}", encode_base64(&jpeg)))
}

#[tauri::command]
fn list_luts(state: State<'_, AppState>) -> Result<Vec<LutItem>, String> {
    let session = state.session.lock().map_err(|_| "session lock poisoned")?;
    let mut items: Vec<LutItem> = lightcraft_engine::presets::PROFILES
        .iter()
        .map(|p| LutItem {
            id: p.id.to_string(),
            name: p.name.to_string(),
            group: p.group.to_string(),
            builtin: true,
        })
        .collect();
    for p in &session.lut_profiles {
        items.push(LutItem {
            id: p.id.clone(),
            name: p.name.clone(),
            group: p.group.clone(),
            builtin: false,
        });
    }
    Ok(items)
}

#[tauri::command]
fn import_cube_lut(paths: Vec<String>, state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
    let clean_paths: Vec<String> = paths
        .into_iter()
        .map(|p| p.trim().trim_matches('\'').trim_matches('"').to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let res = session
        .execute("profile.import", &serde_json::json!({ "paths": clean_paths }))
        .map_err(|e| format!("import lut failed: {e}"))?;
    session.persist_if_dirty();
    Ok(res)
}

#[tauri::command]
fn apply_lut(
    id: String,
    amount: f64,
    target_ids: Option<Vec<u64>>,
    state: State<'_, AppState>,
) -> Result<Option<DevelopDto>, String> {
    let dto = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let targets = resolve_target_ids(&session, target_ids);
        if targets.is_empty() {
            return Ok(None);
        }
        let active_id = session.active();
        for pid in targets {
            let mut s = session
                .develop_of(pid)
                .map(|d| (*d).clone())
                .unwrap_or_default();
            s.profile.id = id.clone();
            s.profile.amount = amount.clamp(0.0, 200.0);
            session
                .set_develop(pid, s, &format!("Profile {id}"))
                .map_err(|e| format!("apply lut failed: {e}"))?;
        }
        session.persist_if_dirty();
        active_id
            .and_then(|pid| session.develop_of(pid))
            .map(|d| DevelopDto::from(d.as_ref()))
    };
    render_active_to_canvas(&state)?;
    Ok(dto)
}

#[tauri::command]
fn set_crop(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    angle: f64,
    rotate90: i32,
    flip_h: bool,
    state: State<'_, AppState>,
) -> Result<Option<DevelopDto>, String> {
    let dto = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let Some(pid) = session.active() else {
            return Ok(None);
        };
        let mut s = session
            .develop_of(pid)
            .map(|d| (*d).clone())
            .unwrap_or_default();
        let nx0 = x0.clamp(0.0, 0.95);
        let ny0 = y0.clamp(0.0, 0.95);
        let nx1 = x1.clamp(nx0 + 0.05, 1.0);
        let ny1 = y1.clamp(ny0 + 0.05, 1.0);
        s.crop.geometry.rect = Rect::new(nx0, ny0, nx1, ny1);
        s.crop.geometry.angle = angle.clamp(-45.0, 45.0);
        s.crop.flip_h = flip_h;
        s.orientation = match rotate90.rem_euclid(360) {
            90 => Orientation::Rotate90,
            180 => Orientation::Rotate180,
            270 => Orientation::Rotate270,
            _ => Orientation::Normal,
        };
        let dto = DevelopDto::from(&s);
        session
            .set_develop(pid, s, "Crop & Geometry")
            .map_err(|e| format!("set_crop failed: {e}"))?;
        session.persist_if_dirty();
        Some(dto)
    };
    render_active_to_canvas(&state)?;
    Ok(dto)
}

#[tauri::command]
fn delete_lut(id: String, state: State<'_, AppState>) -> Result<(), String> {
    let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
    session
        .execute("profile.deleteImported", &serde_json::json!({ "id": id }))
        .map_err(|e| format!("delete lut failed: {e}"))?;
    session.persist_if_dirty();
    Ok(())
}

#[tauri::command]
fn auto_develop(target_ids: Option<Vec<u64>>, state: State<'_, AppState>) -> Result<Option<DevelopDto>, String> {
    let dto = {
        let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
        let targets = resolve_target_ids(&session, target_ids);
        if targets.is_empty() {
            return Ok(None);
        }
        let ids: Vec<u64> = targets.iter().map(|id| id.0).collect();
        session
            .execute("develop.auto", &serde_json::json!({ "ids": ids }))
            .map_err(|e| format!("auto develop failed: {e}"))?;
        session.persist_if_dirty();
        session
            .active()
            .and_then(|pid| session.develop_of(pid))
            .map(|d| DevelopDto::from(d.as_ref()))
    };
    render_active_to_canvas(&state)?;
    Ok(dto)
}

#[tauri::command]
fn export_current_photo(req: ExportReq, app: tauri::AppHandle, state: State<'_, AppState>) -> Result<ExportDone, String> {
    let out_dir = app
        .path()
        .download_dir()
        .or_else(|_| app.path().desktop_dir())
        .map_err(|e| format!("cannot locate download dir: {e}"))?;
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("create dir failed: {e}"))?;

    let mut session = state.session.lock().map_err(|_| "session lock poisoned")?;
    let id = session.active().ok_or_else(|| "当前没有选中的原生照片".to_string())?;
    let p = session
        .catalog
        .photo(id)
        .ok_or_else(|| "photo missing from catalog".to_string())?;
    let stem = std::path::Path::new(&p.file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("WeAre")
        .to_string();

    if req.fmt == "lut" {
        let settings = session.develop_of(id).map(|d| (*d).clone()).unwrap_or_default();
        let cube_text = bake_cube_lut(&settings, req.lut_size);
        let out_path = unique_output_path(&out_dir, &format!("WeAre_{stem}"), "cube");
        std::fs::write(&out_path, cube_text.as_bytes()).map_err(|e| format!("write .cube failed: {e}"))?;
        return Ok(ExportDone {
            output_path: out_path.to_string_lossy().to_string(),
            file_bytes: cube_text.len() as u64,
            width: req.lut_size,
            height: req.lut_size,
        });
    }

    let format = ExportFormat::parse(&req.fmt).unwrap_or(ExportFormat::Jpeg);
    let resize = match req.scale.as_str() {
        "4096" | "2048" | "1080" => Some(Resize {
            mode: ResizeMode::LongEdge,
            value: req.scale.parse::<f32>().unwrap_or(2048.0),
            height: 0,
            dont_enlarge: true,
        }),
        _ => None,
    };
    let color_space = match req.color_space.as_str() {
        "p3" => OutputSpace::DisplayP3,
        "adobergb" => OutputSpace::AdobeRgb,
        _ => OutputSpace::Srgb,
    };
    let opts = ExportOptions {
        format,
        quality: req.quality.clamp(1, 100),
        resize,
        color_space,
        metadata: if req.keep_exif { MetadataPolicy::All } else { MetadataPolicy::None },
        ..ExportOptions::default()
    };

    let exported = export_photo(&mut session, id, &opts, 1)?;
    let ext = format.extension();
    let out_path = unique_output_path(&out_dir, &format!("WeAre_{stem}"), ext);
    std::fs::write(&out_path, &exported.bytes).map_err(|e| format!("write export failed: {e}"))?;

    Ok(ExportDone {
        output_path: out_path.to_string_lossy().to_string(),
        file_bytes: exported.bytes.len() as u64,
        width: exported.width,
        height: exported.height,
    })
}

pub fn run() {
    tauri::Builder::default()
        .manage(AppState {
            canvas: Mutex::new(None),
            session: Mutex::new(Session::new()),
            cached_source: Mutex::new(None),
        })
        .setup(|app| {
            let window = app
                .get_webview_window("main")
                .ok_or("main webview window not found")?;
            let canvas = NativeCanvas::new(&window)?;
            let state = app.state::<AppState>();
            *state.canvas.lock().map_err(|_| "canvas lock poisoned")? = Some(canvas);

            let lib_dir = lightcraft_engine::library::default_dir()
                .unwrap_or_else(|| app.path().app_data_dir().unwrap_or_else(|_| PathBuf::from(".")).join("WeAreLibrary"));
            if let Err(e) = std::fs::create_dir_all(&lib_dir) {
                log::warn!("failed to create library dir: {e}");
            }
            if let Ok(mut session) = state.session.lock() {
                if let Err(e) = session.open_library(&lib_dir, false) {
                    log::warn!("open_library fallback to memory session: {e}");
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| match event {
            WindowEvent::Resized(size) => {
                let state = window.state::<AppState>();
                if let Ok(mut guard) = state.canvas.lock() {
                    if let Some(ref mut canvas) = *guard {
                        let _ = canvas.resize(size.width, size.height);
                    }
                }
            }
            WindowEvent::CloseRequested { .. } => {
                let state = window.state::<AppState>();
                if let Ok(mut session) = state.session.lock() {
                    session.persist_if_dirty();
                    let _ = session.close_library();
                }
            }
            _ => {}
        })
        .invoke_handler(tauri::generate_handler![
            list_library,
            open_photo,
            select_photo,
            set_develop_param,
            set_exposure,
            set_viewport,
            reset_develop,
            undo_develop,
            redo_develop,
            get_thumbnail,
            list_luts,
            import_cube_lut,
            apply_lut,
            set_crop,
            delete_lut,
            auto_develop,
            export_current_photo
        ])
        .run(tauri::generate_context!())
        .expect("error while running WeAre desktop");
}
