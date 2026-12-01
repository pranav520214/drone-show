# Drone Show

Turn any photo into a 3D drone light show in the browser, powered by a Rust + WebAssembly CV pipeline and HTML5 Canvas.

## Features
- **Drag & Drop Photo Upload** with optional caption/name and color themes
- **In-Browser AI Subject Cutout** (MediaPipe `selfie_segmenter`)
- **Rust/WASM CV Pipeline** (`drone-cv/`): 15×15 integral-image local contrast, Difference of Gaussians (DoG) + Sobel contours, and Jarvis-Judice-Ninke stippling
- **3-Stage 3D Animation**: Scattered swarm → rotating 3D Fibonacci sphere → portrait + caption formation with city skyline & fireworks
- **Download Clip**: Record and download a 60fps `.mp4` / `.webm` video of the full show

## Deploy to Vercel
[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/pranav520214/drone-show)

Or via CLI:
```bash
npm i -g vercel
vercel --prod
```

## Rebuild Rust/WASM CV Module (optional)
`drone_cv.wasm` is prebuilt in the repository root, so Vercel needs no build step. To recompile from Rust:
```bash
cd drone-cv
cargo build --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/drone_cv.wasm ../drone_cv.wasm
```
