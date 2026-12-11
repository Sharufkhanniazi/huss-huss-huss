use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use opencv::{
    core::{self, Point, Scalar, Size},
    highgui, imgproc,
    prelude::*,
    videoio,
};
use ort::{session::Session, value::Tensor};
use rodio::{Decoder, DeviceSinkBuilder, MixerDeviceSink, Player};
use std::io::Cursor;
use std::time::{Duration, Instant};

#[derive(PartialEq, Clone, Copy)]
enum ArmState {
    Down,
    Up,
}

const HUSS_PATH: &str = "assets/huss.wav";
const FONT_PATH: &str = "assets/huss-font.ttf";
const INPUT_SIZE: i32 = 192;
const MIN_SCORE: f32 = 0.3;
const RAISE_MARGIN: f32 = 0.05;
const SOUND_COOLDOWN: Duration = Duration::from_millis(150);
const TEXT_DURATION: Duration = Duration::from_millis(600);
// x1, x2, x3... resets to x1 after this long without a HUSS
const STREAK_TIMEOUT: Duration = Duration::from_millis(1500);

// MoveNet keypoint indices
const L_SHOULDER: usize = 5;
const R_SHOULDER: usize = 6;
const L_WRIST: usize = 9;
const R_WRIST: usize = 10;

const ARMS: [(usize, usize, &str); 2] = [
    (L_SHOULDER, L_WRIST, "LEFT"),
    (R_SHOULDER, R_WRIST, "RIGHT"),
];

// Bright colors in BGR order, cycled on every HUSS
const PALETTE: [[u8; 3]; 8] = [
    [180, 105, 255], // hot pink
    [255, 255, 0],   // cyan
    [0, 255, 255],   // yellow
    [50, 255, 50],   // lime
    [0, 165, 255],   // orange
    [255, 0, 255],   // magenta
    [255, 128, 0],   // azure
    [80, 80, 255],   // red
];

fn play_huss(sink: &MixerDeviceSink, bytes: &[u8]) {
    match Decoder::new(Cursor::new(bytes.to_vec())) {
        Ok(source) => {
            let player = Player::connect_new(sink.mixer());
            player.append(source);
            player.detach();
        }
        Err(e) => eprintln!("Could not decode {HUSS_PATH}: {e}"),
    }
}

fn text_width(font: &FontVec, scale: PxScale, text: &str) -> f32 {
    let sf = font.as_scaled(scale);
    let mut width = 0.0;
    let mut prev = None;
    for c in text.chars() {
        let id = sf.glyph_id(c);
        if let Some(p) = prev {
            width += sf.kern(p, id);
        }
        width += sf.h_advance(id);
        prev = Some(id);
    }
    width
}

/// Draws `text` horizontally centered on `cx`, vertically centered on `cy`,
/// alpha-blended onto a BGR Mat. A black shadow is drawn first for contrast.
fn draw_text_centered(
    mat: &mut Mat,
    font: &FontVec,
    scale: PxScale,
    text: &str,
    cx: f32,
    cy: f32,
    bgr: [u8; 3],
) -> opencv::Result<()> {
    let cols = mat.cols();
    let rows = mat.rows();
    let sf = font.as_scaled(scale);
    let start_x = cx - text_width(font, scale, text) / 2.0;
    let baseline = cy + (sf.ascent() + sf.descent()) / 2.0;
    let shadow_off = scale.y * 0.03;

    let data = mat.data_bytes_mut()?;

    // pass 0 = shadow, pass 1 = colored text
    for pass in 0..2 {
        let (off, color) = if pass == 0 {
            (shadow_off, [0u8, 0, 0])
        } else {
            (0.0, bgr)
        };
        let mut x = start_x + off;
        let mut prev = None;
        for c in text.chars() {
            let id = sf.glyph_id(c);
            if let Some(p) = prev {
                x += sf.kern(p, id);
            }
            let glyph = id.with_scale_and_position(scale, point(x, baseline + off));
            x += sf.h_advance(id);
            prev = Some(id);

            if let Some(og) = font.outline_glyph(glyph) {
                let b = og.px_bounds();
                og.draw(|gx, gy, cov| {
                    let px = b.min.x as i32 + gx as i32;
                    let py = b.min.y as i32 + gy as i32;
                    if px < 0 || py < 0 || px >= cols || py >= rows {
                        return;
                    }
                    let idx = ((py * cols + px) * 3) as usize;
                    for k in 0..3 {
                        let old = data[idx + k] as f32;
                        data[idx + k] = (old * (1.0 - cov) + color[k] as f32 * cov) as u8;
                    }
                });
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Audio
    let audio = DeviceSinkBuilder::open_default_sink()?;
    let huss_bytes = std::fs::read(HUSS_PATH)
        .map_err(|e| format!("Could not read {HUSS_PATH}: {e}"))?;
    println!("Loaded {HUSS_PATH} ({} bytes)", huss_bytes.len());

    // Font
    let font_bytes = std::fs::read(FONT_PATH)
        .map_err(|e| format!("Could not read {FONT_PATH}: {e}"))?;
    let font = FontVec::try_from_vec(font_bytes)
        .map_err(|e| format!("{FONT_PATH} is not a valid TTF/OTF font: {e}"))?;

    // Model
    println!("Loading MoveNet...");
    let environment = ort::init().build()?;
    let mut session = Session::builder(&environment)?
        .commit_from_file("models/movenet.onnx")?;

    // Camera
    let mut camera = videoio::VideoCapture::new(0, videoio::CAP_ANY)?;
    if !camera.is_opened()? {
        panic!("Could not open webcam!");
    }
    println!("Webcam + model ready. Press q to quit.");

    let mut states = [ArmState::Down, ArmState::Down]; // [left, right]
    let mut huss_count: u32 = 0; // total since launch
    let mut streak: u32 = 0; // x1, x2, x3...
    let mut last_huss = Instant::now() - STREAK_TIMEOUT * 2;
    let mut last_sound = Instant::now() - SOUND_COOLDOWN;
    let mut color = PALETTE[0];

    loop {
        let mut frame = Mat::default();
        camera.read(&mut frame)?;
        if frame.empty() {
            continue;
        }

        // 1. Resize to 192x192
        let mut small = Mat::default();
        imgproc::resize(
            &frame,
            &mut small,
            Size::new(INPUT_SIZE, INPUT_SIZE),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        )?;

        // 2. BGR -> RGBA
        let bgr = small.data_bytes()?;
        let mut rgba: Vec<u8> = Vec::with_capacity((INPUT_SIZE * INPUT_SIZE * 4) as usize);
        for px in bgr.chunks_exact(3) {
            rgba.push(px[2]);
            rgba.push(px[1]);
            rgba.push(px[0]);
            rgba.push(255);
        }

        // 3. Input tensor [1, 192, 192, 4], uint8
        let input = Tensor::from_array(([1usize, 192, 192, 4], rgba))?;

        // 4. Inference (on the ORIGINAL, un-flipped frame)
        let outputs = session.run(ort::inputs![input])?;
        let (_, kp) = outputs["keypoints"].try_extract_tensor::<f32>()?;

        // 5. Per-arm state machine
        for (i, &(sh, wr, label)) in ARMS.iter().enumerate() {
            let sh_y = kp[sh * 3];
            let sh_s = kp[sh * 3 + 2];
            let wr_y = kp[wr * 3];
            let wr_s = kp[wr * 3 + 2];

            if sh_s > MIN_SCORE && wr_s > MIN_SCORE {
                match states[i] {
                    ArmState::Down if wr_y < sh_y - RAISE_MARGIN => {
                        states[i] = ArmState::Up;
                        huss_count += 1;

                        if last_huss.elapsed() > STREAK_TIMEOUT {
                            streak = 0;
                        }
                        streak += 1;
                        last_huss = Instant::now();
                        color = PALETTE[huss_count as usize % PALETTE.len()];

                        println!("HUSS! #{huss_count} (x{streak}, {label} arm)");

                        if last_sound.elapsed() >= SOUND_COOLDOWN {
                            play_huss(&audio, &huss_bytes);
                            last_sound = Instant::now();
                        }
                    }
                    ArmState::Up if wr_y > sh_y => {
                        states[i] = ArmState::Down;
                    }
                    _ => {}
                }
            }
        }

        // 6. Mirrored copy for display only
        let mut display = Mat::default();
        core::flip(&frame, &mut display, 1)?;

        let w = display.cols() as f32;
        let h = display.rows() as f32;

        // 7. Draw keypoints, mirroring x
        for i in 0..17 {
            let (y, x, score) = (kp[i * 3], kp[i * 3 + 1], kp[i * 3 + 2]);
            if score < MIN_SCORE {
                continue;
            }
            let is_arm_point = i == L_SHOULDER || i == R_SHOULDER || i == L_WRIST || i == R_WRIST;
            let dot = if is_arm_point {
                Scalar::new(0.0, 0.0, 255.0, 0.0)
            } else {
                Scalar::new(0.0, 255.0, 0.0, 0.0)
            };
            imgproc::circle(
                &mut display,
                Point::new(((1.0 - x) * w) as i32, (y * h) as i32),
                5,
                dot,
                -1,
                imgproc::LINE_8,
                0,
            )?;
        }

        // 8. Big centered "Huss" + "x{streak}" with a quick pop animation
        let age = last_huss.elapsed();
        if age < TEXT_DURATION {
            let pop = 1.0 + 0.25 * (1.0 - (age.as_secs_f32() / 0.12).min(1.0));
            let huss_scale = PxScale::from(h * 0.28 * pop);
            let count_scale = PxScale::from(h * 0.12 * pop);

            draw_text_centered(
                &mut display,
                &font,
                huss_scale,
                "Huss",
                w / 2.0,
                h / 2.0 - h * 0.04,
                color,
            )?;
            draw_text_centered(
                &mut display,
                &font,
                count_scale,
                &format!("x{streak}"),
                w / 2.0,
                h / 2.0 + h * 0.17,
                color,
            )?;
        }

        highgui::imshow("HUSS Engine", &display)?;
        if highgui::wait_key(1)? == 113 {
            break;
        }
    }
    Ok(())
}