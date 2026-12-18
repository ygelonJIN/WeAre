use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct ViewportUniform {
    /// [surface_w, surface_h, image_w, image_h]
    pub dims: [f32; 4],
    /// [pan_x_px, pan_y_px, zoom, dark_mode (1.0 = dark, 0.0 = light)]
    pub view: [f32; 4],
}

const PRESENT_WGSL: &str = r#"
struct Viewport {
    dims: vec4<f32>,
    view: vec4<f32>,
};

@group(0) @binding(0) var<uniform> vp: Viewport;
@group(0) @binding(1) var img_tex: texture_2d<f32>;
@group(0) @binding(2) var img_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv_px: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = pos[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    let ndc_to_px = vec2<f32>((p.x * 0.5 + 0.5) * vp.dims.x, (0.5 - p.y * 0.5) * vp.dims.y);
    out.uv_px = ndc_to_px;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let surf = vp.dims.xy;
    let img = vp.dims.zw;
    let dark = vp.view.w > 0.5;

    // Linear RGB values matching sRGB #0b0c10 (dark) and #e4e7ef (light) with visible 28px grid
    let bg_base = select(vec3<f32>(0.776, 0.800, 0.863), vec3<f32>(0.0034, 0.0037, 0.0056), dark);
    let grid_col = select(vec3<f32>(0.620, 0.650, 0.720), vec3<f32>(0.0160, 0.0170, 0.0220), dark);
    let gx = abs((in.uv_px.x % 56.0));
    let gy = abs((in.uv_px.y % 56.0));
    let on_grid = (gx < 2.0) || (gy < 2.0);
    let bg = select(bg_base, grid_col, on_grid);

    if img.x <= 0.0 || img.y <= 0.0 {
        return vec4<f32>(bg, 1.0);
    }

    let center = surf * 0.5 + vp.view.xy;
    let zoom = max(vp.view.z, 0.01);
    let half_size = img * 0.5 * zoom;
    let rel = (in.uv_px - (center - half_size)) / (img * zoom);

    if rel.x >= 0.0 && rel.x <= 1.0 && rel.y >= 0.0 && rel.y <= 1.0 {
        let texel = textureSampleLevel(img_tex, img_samp, rel, 0.0);
        return vec4<f32>(texel.rgb, 1.0);
    }
    return vec4<f32>(bg, 1.0);
}
"#;

pub struct NativeCanvas {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,
    image_size: (u32, u32),
    pan: (f32, f32),
    zoom: f32,
    dark_mode: bool,
}

impl NativeCanvas {
    pub fn new(window: &tauri::WebviewWindow) -> Result<Self, String> {
        let size = window.inner_size().map_err(|e| e.to_string())?;
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::default();

        let surface = create_underlay_surface(&instance, window)?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no compatible GPU adapter: {e}"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("weare-canvas-device"),
            ..Default::default()
        }))
        .map_err(|e| format!("request_device failed: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let mut config = surface
            .get_default_config(&adapter, width, height)
            .ok_or_else(|| "surface unsupported by adapter".to_string())?;
        config.format = format;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("weare-present-shader"),
            source: wgpu::ShaderSource::Wgsl(PRESENT_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("weare-present-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("weare-present-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("weare-present-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform = ViewportUniform {
            dims: [width as f32, height as f32, 0.0, 0.0],
            view: [0.0, 0.0, 1.0, 1.0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("weare-viewport-uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let dummy_tex = create_rgba8_texture(&device, &queue, 1, 1, &[0, 0, 0, 255]);
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = make_bind_group(&device, &bind_group_layout, &uniform_buf, &dummy_view, &sampler);

        let canvas = Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_group_layout,
            uniform_buf,
            sampler,
            bind_group,
            image_size: (0, 0),
            pan: (0.0, 0.0),
            zoom: 1.0,
            dark_mode: true,
        };
        canvas.render()?;
        Ok(canvas)
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.upload_uniform();
        self.render()
    }

    pub fn set_viewport(&mut self, pan_x: f32, pan_y: f32, zoom: f32, dark_mode: bool) -> Result<(), String> {
        self.pan = (pan_x, pan_y);
        self.zoom = zoom;
        self.dark_mode = dark_mode;
        self.upload_uniform();
        self.render()
    }

    pub fn upload_rgba8(&mut self, width: u32, height: u32, pixels: &[u8]) -> Result<(), String> {
        let tex = create_rgba8_texture(&self.device, &self.queue, width.max(1), height.max(1), pixels);
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.bind_group = make_bind_group(&self.device, &self.bind_group_layout, &self.uniform_buf, &view, &self.sampler);
        self.image_size = (width, height);
        self.upload_uniform();
        self.render()
    }

    fn upload_uniform(&self) {
        let u = ViewportUniform {
            dims: [self.config.width as f32, self.config.height as f32, self.image_size.0 as f32, self.image_size.1 as f32],
            view: [self.pan.0, self.pan.1, self.zoom, if self.dark_mode { 1.0 } else { 0.0 }],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    pub fn render(&self) -> Result<(), String> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
            wgpu::CurrentSurfaceTexture::Validation => return Err("wgpu surface validation error".into()),
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("weare-present-encoder"),
        });
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("weare-present-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&self.pipeline);
            rp.set_bind_group(0, &self.bind_group, &[]);
            rp.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        Ok(())
    }
}

fn create_rgba8_texture(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32, data: &[u8]) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("weare-photo-tex"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    tex
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform: &wgpu::Buffer,
    tex_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("weare-present-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(tex_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Mount underlay NSView inside WryWebViewParent below WKWebView on macOS.
#[cfg(target_os = "macos")]
fn create_underlay_surface(instance: &wgpu::Instance, window: &tauri::WebviewWindow) -> Result<wgpu::Surface<'static>, String> {
    use objc2::{MainThreadMarker, MainThreadOnly};
    use objc2::rc::Retained;
    use objc2_app_kit::{NSAutoresizingMaskOptions, NSColor, NSView, NSWindow, NSWindowOrderingMode};
    use objc2_foundation::{NSPoint, NSRect, NSSize};

    let ns_win_ptr = window.ns_window().map_err(|e| e.to_string())?;
    let ns_view_ptr = window.ns_view().map_err(|e| e.to_string())?;
    let mtm = MainThreadMarker::new().ok_or("must initialize canvas on main thread")?;

    let ns_window: &NSWindow = unsafe { &*(ns_win_ptr as *const NSWindow) };
    let parent_view: &NSView = unsafe { &*(ns_view_ptr as *const NSView) };

    ns_window.setOpaque(false);
    ns_window.setBackgroundColor(Some(&NSColor::clearColor()));

    let scale = window.scale_factor().unwrap_or(1.0);
    let inner = window.inner_size().map_err(|e| e.to_string())?;
    let logical_w = (inner.width as f64 / scale).max(1.0);
    let logical_h = (inner.height as f64 / scale).max(1.0);
    let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(logical_w, logical_h));

    let metal_layer_ptr: *mut objc2::runtime::AnyObject = unsafe {
        let cls = objc2::runtime::AnyClass::get(c"CAMetalLayer").ok_or("CAMetalLayer class missing")?;
        let layer: *mut objc2::runtime::AnyObject = objc2::msg_send![cls, layer];
        let _: () = objc2::msg_send![layer, setFrame: rect];
        let _: () = objc2::msg_send![layer, setContentsScale: scale];
        let _: () = objc2::msg_send![layer, setOpaque: true];
        layer
    };

    let underlay: Retained<NSView> = NSView::initWithFrame(NSView::alloc(mtm), rect);
    // Layer-hosting NSView rule on macOS: setLayer BEFORE setWantsLayer(true).
    unsafe {
        let _: () = objc2::msg_send![&*underlay, setLayer: metal_layer_ptr];
    }
    underlay.setWantsLayer(true);
    underlay.setAutoresizingMask(NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewHeightSizable);

    if let Some(wk_view) = parent_view.subviews().firstObject() {
        parent_view.addSubview_positioned_relativeTo(&underlay, NSWindowOrderingMode::Below, Some(&wk_view));
    } else {
        parent_view.addSubview(&underlay);
    }

    let layer_ptr = metal_layer_ptr as *mut std::ffi::c_void;
    std::mem::forget(underlay);

    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer_ptr))
            .map_err(|e| format!("create_surface_unsafe failed: {e}"))
    }
}

#[cfg(not(target_os = "macos"))]
fn create_underlay_surface(instance: &wgpu::Instance, window: &tauri::WebviewWindow) -> Result<wgpu::Surface<'static>, String> {
    use raw_window_handle::HasWindowHandle;
    let raw_win = window.window_handle().map_err(|e| e.to_string())?.as_raw();
    let raw_disp = window.display_handle().map_err(|e| e.to_string())?.as_raw();
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_disp),
                raw_window_handle: raw_win,
            })
            .map_err(|e| format!("create_surface_unsafe failed: {e}"))
    }
}
