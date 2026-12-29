# RoadCheck AI website

The final Model 1 export runs entirely in the browser through ONNX Runtime Web 1.22.0 WASM. JPG and PNG upload and drag-and-drop trigger local inference. The result includes segmentation overlays, count, confidence, image coverage and inference latency. No GPU, backend or Colab runtime is needed by the website.

## Local demo

Use Node.js 24 and pnpm 11.25.0. From the `web/` directory, run `pnpm install --frozen-lockfile`, `pnpm test`, and `pnpm build`. The build copies the exact stock WASM runtime files from the pinned package into `public/runtime/`, then Vite creates the deployable `dist/` directory. From the repository root, run `python web/serve_demo.py` and open `http://127.0.0.1:8765/`.

For a real image, select any of the three licensed examples in `examples/`. The model and metadata under `public/models/` are already included. The site checks the model file's SHA-256 before allowing predictions. The original pretrained model was fine-tuned in Colab and its corresponding source, weights and license are included in the project. Site and runtime assets load from the relative repository path without CDN requests.

## GitHub Pages

The manual workflow `.github/workflows/pages.yml` tests and builds the exact locked source and verifies the ONNX checksum before uploading only `web/dist`. The team administrator needs to select **Settings → Pages → Source: GitHub Actions**, then run **Actions → Deploy RoadCheck AI to GitHub Pages** after approving publication. The live site address is `https://fmszfahad-stack.github.io/sda-aie-212-capstone/`. The workflow reports the deployed URL. The live site passed all three public photograph checks, matching Python detection counts and coverage within tolerance. See [hosted verification](../reports/evidence/pages-hosted.json). No private data or Python model is served by the Pages artifact; the corresponding model checkpoints remain available from the source repository.

The public JPEGs and eight previously saved reference images passed a local verification at the repository subpath. With Playwright and Chromium available, run `node web/verify-pages.cjs` from the repository root for the local compiled site or `node web/verify-pages.cjs https://fmszfahad-stack.github.io/sda-aie-212-capstone/` for the live site. It compares all three public example predictions with their saved Python JSON, checks all requests stay on the hosting origin and records the result. To repeat private parity checks, `node web/verify-browser.cjs path/to/parity/evidence` uses a full set of reference fixtures from `src/deploy.py`.

See [license review](../LICENSING.md), [model card](../MODEL_CARD.md) and [actual results](../reports/results.md).
