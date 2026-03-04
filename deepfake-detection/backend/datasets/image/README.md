# Image Training Dataset

Put labeled training images here before running training.

Required structure:

- `real/` → authentic images
- `fake/` → deepfake/manipulated images

Supported formats are those decodable by TensorFlow/OpenCV (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`).

Minimum recommendation for useful results:

- At least `500+` images per class for a basic prototype
- Balanced class counts (`real` ~= `fake`)
- Diverse faces, lighting, devices, compression levels

Run training from project root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\backend\training\run_training.ps1 -DatasetDir .\backend\datasets\image -Epochs 12 -BatchSize 16
```

Quick import from existing labeled folders:

```powershell
Set-Location .\backend\training
powershell -ExecutionPolicy Bypass -File .\import_image_dataset.ps1 -RealSource "D:\\data\\real" -FakeSource "D:\\data\\fake" -Recurse -ClearTarget
```

Artifacts generated in `backend/model/`:

